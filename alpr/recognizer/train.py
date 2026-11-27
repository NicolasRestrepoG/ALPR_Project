"""The training loop (plan §9.5, Sprint 4.2), built to run locally.

    AdamW (β 0.9/0.999, weight decay 0.05, none on norms, biases, embeddings)
    OneCycle (max_lr 2e-3 — the plan's 3e-3 diverged briefly at its peak — pct_start
    0.15, div 25, final_div 1e4), batch 256
    gradient clip at global norm 5.0; label smoothing 0.05 on the six heads
    validity: BCE-with-logits, pos_weight = negatives / positives, weight 0.3
    negatives: the six character losses are masked out entirely
    EMA 0.999 with warmup — evaluated, selected and exported

**Devices.** Training runs on CUDA (bf16 autocast), Apple MPS (fp32 — bf16 is slower
there, measured) or CPU. **Every reported metric is computed on the CPU**, from the
EMA weights, so numbers do not depend on which accelerator trained the model.

**Honest selection.** `best.pt` is chosen by synthetic-validation exact match only.
Real-set metrics are written to their own file and no code path that selects a
checkpoint reads them — otherwise the reported real number is inflated by the
epoch-to-epoch noise.

**Gate.** At the end of stage A the six attention peaks must be ordered left to
right; if not, the run stops (`--no-gate` overrides): the head is mis-wired or the
render geometry disagrees with the plate.

Run directory, `data/runs/<time>_<corpus>/`:

    config.json           everything needed to reproduce, incl. the corpus hash
    log.txt               the per-epoch lines
    metrics_synth.jsonl   synthetic validation, per epoch (selection reads this)
    metrics_real.jsonl    real test set, per epoch (nothing reads this to select)
    status.json           live progress, rewritten every few seconds
    progress.png          accuracy and loss curves, per epoch
    attention.png/.json   the attention-drift diagnostic
    last.pt, best.pt      checkpoints (EMA weights; last.pt also resumes)
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from alpr.data_sources.storage import DataPaths
from alpr.recognizer.data import (
    CorpusData,
    RealSet,
    load_corpus,
    load_real,
    resolve_corpus,
    sampling_weights,
    stage_for,
)
from alpr.recognizer.diagnostics import AttentionLog, is_monotonic, peaks
from alpr.recognizer.model import MEAN, STD, Recognizer, count_params

RUNS_DIR = "runs"


@dataclass
class TrainConfig:
    corpus: str | None = None  # hash, prefix or path; None = newest
    epochs: int = 40
    batch: int = 256
    #: The plan's 3e-3 collapsed the first local run for two epochs right after the
    #: warm-up peak (epoch 8: every metric 0%, recovered by epoch 10).
    max_lr: float = 2e-3
    weight_decay: float = 0.05
    label_smoothing: float = 0.05
    validity_weight: float = 0.3
    ema: float = 0.999
    clip: float = 5.0
    seed: int = 0
    device: str = "auto"
    gate: bool = True
    diversity_epochs: int = 0  # plan's anti-collapse penalty; off unless needed
    eval_batch: int = 128
    val_fraction: float = 0.02
    name: str | None = None


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_input(images: np.ndarray | Tensor, device: torch.device) -> Tensor:
    """uint8 (B, 96, 192, 3) → normalised float (B, 3, 96, 192) on `device`."""
    t = torch.as_tensor(images).to(device, non_blocking=True)
    # .contiguous(): a permuted view keeps channels-last strides, and every
    # convolution then runs ~35% slower on MPS (measured).
    return ((t.permute(0, 3, 1, 2).contiguous().float() / 255.0) - MEAN) / STD


# --------------------------------------------------------------------------- #
# Losses, EMA, metrics
# --------------------------------------------------------------------------- #


def compute_loss(
    out: Any,
    letters: Tensor,
    digits: Tensor,
    positive: Tensor,
    cfg: TrainConfig,
    pos_weight: Tensor,
    diversity: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Total loss and the per-sample character loss (for stage D's hard mining)."""
    ce = nn.functional.cross_entropy
    per = torch.zeros(positive.shape[0], device=positive.device)
    for k in range(3):
        per = per + ce(
            out.letters[k].float(),
            letters[:, k],
            reduction="none",
            label_smoothing=cfg.label_smoothing,
        )
        per = per + ce(
            out.digits[k].float(),
            digits[:, k],
            reduction="none",
            label_smoothing=cfg.label_smoothing,
        )
    mask = positive.float()
    char = (per * mask).sum() / mask.sum().clamp(min=1.0)  # negatives masked out entirely
    validity = nn.functional.binary_cross_entropy_with_logits(
        out.validity.float(), mask, pos_weight=pos_weight
    )
    loss = char + cfg.validity_weight * validity
    if diversity > 0:  # penalise queries sharing columns (anti-collapse)
        a = out.attention.float()
        gram = torch.einsum("bqc,bkc->bqk", a, a)
        off = gram - torch.diag_embed(torch.diagonal(gram, dim1=1, dim2=2))
        loss = loss + diversity * off.mean()
    return loss, (per * mask).detach()


class EMA:
    """Exponential moving average of weights (and BN buffers), warmup decay
    min(decay, (1 + n) / (10 + n))."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.n = 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        mine = [p for p in self.model.parameters()]
        theirs = [p.detach() for p in model.parameters()]
        torch._foreach_mul_(mine, d)  # batched: one kernel launch per op, not per tensor
        torch._foreach_add_(mine, theirs, alpha=1 - d)
        for e, b in zip(self.model.buffers(), model.buffers(), strict=True):
            e.copy_(b)


@torch.no_grad()
def predict(model: nn.Module, images: np.ndarray, batch: int = 128) -> dict[str, np.ndarray]:
    """CPU inference over uint8 crops: predicted indices, validity probability and
    attention."""
    model.eval()
    preds, valid, att = [], [], []
    for i in range(0, len(images), batch):
        out = model(to_input(images[i : i + batch], torch.device("cpu")))
        preds.append(torch.stack([o.argmax(-1) for o in out.logits], 1).numpy())
        valid.append(out.validity.sigmoid().numpy())
        att.append(out.attention.numpy())
    if not preds:
        return {
            "pred": np.zeros((0, 6), int),
            "valid": np.zeros(0),
            "attention": np.zeros((0, 6, 24)),
        }
    return {
        "pred": np.concatenate(preds),
        "valid": np.concatenate(valid),
        "attention": np.concatenate(att),
    }


def metrics(
    pred: dict[str, np.ndarray],
    letters: np.ndarray,
    digits: np.ndarray,
    positive: np.ndarray,
    groups: list[str] | None = None,
) -> dict[str, Any]:
    """Exact match and per-character accuracy on positives; validity accept rates."""
    gold = np.concatenate([letters, digits], axis=1)
    p = positive.astype(bool)
    hit = pred["pred"][p] == gold[p]
    out: dict[str, Any] = {
        "n_pos": int(p.sum()),
        "n_neg": int((~p).sum()),
        "exact": float(hit.all(1).mean()) if p.any() else float("nan"),
        "char": float(hit.mean()) if p.any() else float("nan"),
        "per_position": hit.mean(0).round(4).tolist() if p.any() else [],
        "true_accept": float((pred["valid"][p] > 0.5).mean()) if p.any() else float("nan"),
        "false_accept": float((pred["valid"][~p] > 0.5).mean()) if (~p).any() else float("nan"),
    }
    if groups is not None and p.any():
        by_car: dict[str, list[bool]] = {}
        for g, ok in zip(np.array(groups)[p], hit.all(1), strict=True):
            by_car.setdefault(str(g), []).append(bool(ok))
        out["exact_per_car"] = float(np.mean([np.mean(v) for v in by_car.values()]))
        out["n_cars"] = len(by_car)
    return out


def select_best(synth_history: list[dict[str, Any]]) -> int:
    """Epoch to keep: highest synthetic-validation exact match. Takes only synthetic
    metrics by design — the real-set file is never an input here."""
    best = max(synth_history, key=lambda m: (m["exact"], -m["epoch"]))
    return int(best["epoch"])


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #


def param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.ndim <= 1 or name.endswith(("head.pos", "head.queries")):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


@dataclass
class Trainer:
    cfg: TrainConfig
    paths: DataPaths
    log: Any = print  # line sink (the CLI passes tqdm.write)
    progress: bool = True
    run_dir: Path | None = None
    corpus: CorpusData | None = field(default=None, repr=False)
    real: RealSet | None = field(default=None, repr=False)

    def _write(self, name: str, text: str, mode: str = "a") -> None:
        with (self.run_dir / name).open(mode) as fh:
            fh.write(text)

    def say(self, line: str) -> None:
        self.log(line)
        self._write("log.txt", line + "\n")

    def setup(self, resume: Path | None = None) -> None:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.device = pick_device(cfg.device)
        corpus_path = resolve_corpus(self.paths, cfg.corpus)
        if resume is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            name = cfg.name or f"{stamp}_{corpus_path.name[:8]}"
            self.run_dir = self.paths.root / RUNS_DIR / name
            self.run_dir.mkdir(parents=True, exist_ok=False)
        else:
            # A resumed run keeps its own settings: the OneCycle schedule is fixed by
            # the total step count. Only the device may change.
            self.run_dir = Path(resume)
            saved = json.loads((self.run_dir / "config.json").read_text())
            known = {f for f in TrainConfig.__dataclass_fields__}
            self.cfg = cfg = TrainConfig(
                **({k: v for k, v in saved.items() if k in known} | {"device": cfg.device})
            )
            corpus_path = Path(saved["corpus_path"])
        self.corpus = self.corpus or load_corpus(corpus_path, val_fraction=cfg.val_fraction)
        if self.real is None:
            try:
                self.real = load_real(self.paths)
            except Exception as exc:  # noqa: BLE001 — a missing gauge must not stop training
                self.say(f"note: no real test set ({exc}); training without the gauge")
                self.real = None

        self.model = Recognizer().to(self.device)
        self.ema = EMA(self.model, cfg.ema)
        self.cpu_model = Recognizer().eval()
        self.opt = torch.optim.AdamW(
            param_groups(self.model, cfg.weight_decay), lr=cfg.max_lr, betas=(0.9, 0.999)
        )
        self.steps_per_epoch = max(1, len(self.corpus.train) // cfg.batch)
        self.sched = torch.optim.lr_scheduler.OneCycleLR(
            self.opt,
            max_lr=cfg.max_lr,
            total_steps=cfg.epochs * self.steps_per_epoch,
            pct_start=0.15,
            div_factor=25.0,
            final_div_factor=1e4,
        )
        tr = self.corpus.train
        n_pos = max(1, int(tr.positive.sum()))
        self.pos_weight = torch.tensor((len(tr) - n_pos) / n_pos, device=self.device)
        self.last_loss = np.full(len(tr), np.nan)
        self.attention = AttentionLog()
        self.start_epoch = 1
        if resume is not None:
            self._load_state(self.run_dir / "last.pt")
        else:
            config = asdict(cfg) | {
                "corpus_hash": self.corpus.hash,
                "corpus_path": str(self.corpus.path),
                "device": str(self.device),
                "params": count_params(self.model),
                "train_size": len(tr),
                "val_size": len(self.corpus.val),
                "real_size": len(self.real) if self.real is not None else 0,
                "torch": torch.__version__,
            }
            self._write("config.json", json.dumps(config, indent=2) + "\n", "w")

    # -- checkpoints -------------------------------------------------------- #

    def _state(self, epoch: int) -> dict[str, Any]:
        return {
            "epoch": epoch,
            "ema": self.ema.model.state_dict(),
            "ema_n": self.ema.n,
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "last_loss": self.last_loss,
            "attention": {"epochs": self.attention.epochs, "maps": self.attention.maps},
            "rng": self.rng.bit_generator.state,
            "corpus_hash": self.corpus.hash,
            "config": asdict(self.cfg),
        }

    def _load_state(self, path: Path) -> None:
        st = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(st["model"])
        self.ema.model.load_state_dict(st["ema"])
        self.ema.n = st["ema_n"]
        self.opt.load_state_dict(st["opt"])
        self.sched.load_state_dict(st["sched"])
        self.last_loss = st["last_loss"]
        self.attention = AttentionLog(
            list(st["attention"]["epochs"]), list(st["attention"]["maps"])
        )
        self.rng.bit_generator.state = st["rng"]
        self.start_epoch = st["epoch"] + 1
        self.say(f"resumed from {path} at epoch {self.start_epoch}")

    def _save(self, epoch: int, best: bool) -> None:
        st = self._state(epoch)
        torch.save(st, self.run_dir / "last.pt")
        if best:
            slim = {
                "epoch": epoch,
                "ema": st["ema"],
                "corpus_hash": self.corpus.hash,
                "config": st["config"],
            }
            torch.save(slim, self.run_dir / "best.pt")

    # -- epochs ------------------------------------------------------------- #

    def _status(self, **kw: Any) -> None:
        self._write("status.json", json.dumps(kw | {"updated": time.time()}) + "\n", "w")

    def train_epoch(self, epoch: int) -> dict[str, float]:
        cfg = self.cfg
        tr = self.corpus.train
        stage = stage_for(epoch, cfg.epochs)
        w = sampling_weights(tr, stage, self.last_loss)
        order = self.rng.choice(len(tr), size=self.steps_per_epoch * cfg.batch, p=w)
        letters = torch.as_tensor(tr.letters)
        digits = torch.as_tensor(tr.digits)
        positive = torch.as_tensor(tr.positive)
        diversity = 0.05 if epoch <= cfg.diversity_epochs else 0.0
        amp = self.device.type == "cuda"
        self.model.train()
        bar = None
        if self.progress:
            from tqdm import tqdm

            bar = tqdm(
                total=self.steps_per_epoch,
                desc=f"epoch {epoch}/{cfg.epochs} [{stage.name}]",
                leave=False,
                dynamic_ncols=True,
            )
        t0, seen, last_status = time.time(), 0, 0.0
        # Running totals stay on the device: reading a value back every step forces
        # the GPU to drain its queue (measured: ~35% of throughput on MPS).
        tot_dev = torch.zeros((), device=self.device)
        per_losses: list[tuple[np.ndarray, Tensor]] = []
        shown = float("nan")

        def gather(s: int) -> tuple[np.ndarray, Tensor]:
            idx = order[s * cfg.batch : (s + 1) * cfg.batch]
            return idx, torch.from_numpy(tr.images[idx])

        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(1)  # prefetch the next batch while this one trains
        nxt = pool.submit(gather, 0)
        for s in range(self.steps_per_epoch):
            idx, batch = nxt.result()
            if s + 1 < self.steps_per_epoch:
                nxt = pool.submit(gather, s + 1)
            x = to_input(batch, self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                out = self.model(x)
            loss, per = compute_loss(
                out,
                letters[idx].to(self.device),
                digits[idx].to(self.device),
                positive[idx].to(self.device),
                cfg,
                self.pos_weight,
                diversity,
            )
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), cfg.clip)
            self.opt.step()
            self.sched.step()
            self.ema.update(self.model)
            tot_dev += loss.detach() * len(idx)
            per_losses.append((idx, per))
            seen += len(idx)
            rate = seen / max(time.time() - t0, 1e-6)
            if s % 20 == 0 or s == self.steps_per_epoch - 1:  # occasional sync only
                shown = float(tot_dev) / seen
                if not math.isfinite(shown):
                    raise FloatingPointError(f"loss became {shown} at epoch {epoch}, step {s}")
            if bar is not None:
                bar.set_postfix(
                    loss=f"{shown:.3f}",
                    lr=f"{self.sched.get_last_lr()[0]:.1e}",
                    sps=f"{rate:.0f}",
                )
                bar.update(1)
            if time.time() - last_status > 3:
                left = (self.steps_per_epoch - s - 1) * cfg.batch / rate
                left += (cfg.epochs - epoch) * self.steps_per_epoch * cfg.batch / rate
                self._status(
                    state="training",
                    epoch=epoch,
                    epochs=cfg.epochs,
                    stage=stage.name,
                    step=s + 1,
                    steps=self.steps_per_epoch,
                    loss=shown,
                    samples_per_s=rate,
                    eta_s=left,
                )
                last_status = time.time()
        pool.shutdown(wait=False)
        if bar is not None:
            bar.close()
        for idx, per in per_losses:  # one transfer per epoch, for stage D's hard mining
            self.last_loss[idx] = per.cpu().numpy()
        return {
            "loss": float(tot_dev) / max(seen, 1),
            "seconds": time.time() - t0,
            "severity_max": stage.severity_max,
            "stage": stage.name,
        }

    def evaluate(self, epoch: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Synthetic validation and real set, on the CPU, from the EMA weights."""
        self.cpu_model.load_state_dict({k: v.cpu() for k, v in self.ema.model.state_dict().items()})
        val = self.corpus.val
        p = predict(self.cpu_model, val.images, self.cfg.eval_batch)
        synth = {"epoch": epoch} | metrics(p, val.letters, val.digits, val.positive)
        att = p["attention"][val.positive] if val.positive.any() else p["attention"]
        self.attention.add(epoch, att)
        real = None
        if self.real is not None:
            r = self.real
            pr = predict(self.cpu_model, r.images, self.cfg.eval_batch)
            real = {"epoch": epoch} | metrics(pr, r.letters, r.digits, r.positive, r.groups)
        return synth, real

    def run(self, resume: Path | None = None) -> Path:
        self.setup(resume)
        cfg = self.cfg
        synth_hist: list[dict[str, Any]] = []
        mfile = self.run_dir / "metrics_synth.jsonl"
        if mfile.exists():
            synth_hist = [json.loads(line) for line in mfile.read_text().splitlines()]
        if resume is None:
            self.say(
                f"run {self.run_dir.name}: corpus {self.corpus.hash}, "
                f"{len(self.corpus.train)} train / {len(self.corpus.val)} val / "
                f"{len(self.real) if self.real else 0} real, device {self.device}, "
                f"{cfg.epochs} epochs x {self.steps_per_epoch} steps of {cfg.batch}"
            )
        from alpr.recognizer.monitor import epoch_line, save_progress

        for epoch in range(self.start_epoch, cfg.epochs + 1):
            tr = self.train_epoch(epoch)
            self._status(state="evaluating", epoch=epoch, epochs=cfg.epochs)
            synth, real = self.evaluate(epoch)
            synth |= {
                "loss": tr["loss"],
                "seconds": tr["seconds"],
                "stage": tr["stage"],
                "severity_max": tr["severity_max"],
                "lr": self.sched.get_last_lr()[0],
            }
            synth_hist.append(synth)
            self._write("metrics_synth.jsonl", json.dumps(synth) + "\n")
            if real is not None:
                self._write("metrics_real.jsonl", json.dumps(real) + "\n")
            best_epoch = select_best(synth_hist)
            self._save(epoch, best=best_epoch == epoch)
            self.attention.save(self.run_dir / "attention.json")
            self.attention.save_figure(self.run_dir / "attention.png")
            save_progress(self.run_dir)
            line = epoch_line(synth, real, peaks(self.attention.maps[-1]), best_epoch == epoch)
            self.say(line)
            self._status(state="training", epoch=epoch, epochs=cfg.epochs, last_line=line)
            if cfg.gate and tr["stage"] == "A" and stage_for(epoch + 1, cfg.epochs).name != "A":
                cols = peaks(self.attention.maps[-1])
                if not is_monotonic(cols):
                    self.say(
                        f"GATE FAILED after stage A: attention peaks {cols} are not ordered. "
                        "Stopping — see attention.png (override with --no-gate)."
                    )
                    self._status(state="stopped: attention gate", epoch=epoch, epochs=cfg.epochs)
                    return self.run_dir
                self.say(f"gate passed: attention ordered {cols} at the end of stage A")
        self._status(
            state="done", epoch=cfg.epochs, epochs=cfg.epochs, best_epoch=select_best(synth_hist)
        )
        self.say(f"done. best epoch by synthetic validation: {select_best(synth_hist)} → best.pt")
        return self.run_dir


def load_checkpoint(path: Path | str) -> Recognizer:
    """A trained Recognizer (EMA weights) on the CPU, ready for `read()`."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    model = Recognizer()
    model.load_state_dict(st["ema"])
    return model.eval()
