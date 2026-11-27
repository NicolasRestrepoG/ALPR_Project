"""Watching a run: the per-epoch line, the progress chart, and `evaluate status`.

The epoch line is the plan's most important line in Phase 4 — synthetic, real and
the gap between them, from epoch 1:

    ep  5/40 B s≤0.30 loss 1.23 | synth 91.2% (char 98.5%) | real 54.0% (char 88.1%,
    cars 52.0%) | gap 37.2 | valid TA 97% FA 8% | attn [2,6,10,14,18,22] ok | 31 s *

`*` marks a new best by synthetic validation. A model at 60% synthetic and 4% real
at epoch 3 has a broken generator; this line shows it within minutes.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from alpr.data_sources.storage import DataPaths
from alpr.recognizer.diagnostics import is_monotonic


def _pct(v: float) -> str:
    return "  -  " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:4.1f}%"


def epoch_line(
    synth: dict[str, Any], real: dict[str, Any] | None, cols: list[int], best: bool = False
) -> str:
    s = (
        f"ep {synth['epoch']:>3} {synth.get('stage', '?')} s≤{synth.get('severity_max', 1):.2f} "
        f"loss {synth.get('loss', float('nan')):.3f} | synth {_pct(synth['exact'])} "
        f"(char {_pct(synth['char'])})"
    )
    if real is not None:
        gap = 100 * (synth["exact"] - real["exact"])
        s += (
            f" | real {_pct(real['exact'])} (char {_pct(real['char'])}, "
            f"cars {_pct(real.get('exact_per_car', float('nan')))}) | gap {gap:4.1f}"
            f" | valid TA {_pct(real['true_accept'])} FA {_pct(real['false_accept'])}"
        )
    else:
        s += f" | valid TA {_pct(synth['true_accept'])} FA {_pct(synth['false_accept'])}"
    s += f" | attn {cols} {'ok' if is_monotonic(cols) else 'NOT ORDERED'}"
    s += f" | {synth.get('seconds', 0):.0f} s"
    return s + (" *" if best else "")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# progress.png
# --------------------------------------------------------------------------- #

W, H, PAD = 900, 300, 50
STAGE_TINT = {
    "A": (235, 245, 255),
    "B": (240, 255, 240),
    "C": (255, 250, 235),
    "D": (255, 240, 240),
}


def _panel(
    title: str,
    series: list[tuple[str, list[float], tuple[int, int, int]]],
    epochs: list[int],
    stages: list[str],
    total: int,
    y_range: tuple[float, float],
    fmt: str,
) -> np.ndarray:
    img = np.full((H, W, 3), 255, np.uint8)
    x0, x1, y0, y1 = PAD, W - 20, 30, H - 35
    lo, hi = y_range

    def X(e: float) -> int:
        return int(x0 + (x1 - x0) * (e - 0.5) / max(total, 1))

    def Y(v: float) -> int:
        return int(y1 - (y1 - y0) * (min(max(v, lo), hi) - lo) / max(hi - lo, 1e-9))

    for e, st in zip(epochs, stages, strict=True):
        cv2.rectangle(
            img, (X(e - 0.5), y0), (X(e + 0.5), y1), STAGE_TINT.get(st, (250, 250, 250)), -1
        )
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        cv2.line(img, (x0, Y(v)), (x1, Y(v)), (225, 225, 225), 1)
        cv2.putText(
            img, fmt.format(v), (4, Y(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1
        )
    cv2.rectangle(img, (x0, y0), (x1, y1), (150, 150, 150), 1)
    cv2.putText(img, title, (x0, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    lx = x0 + 260
    for name, vals, color in series:
        pts = [
            (X(e), Y(v))
            for e, v in zip(epochs, vals, strict=False)
            if v is not None and not math.isnan(v)
        ]
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, np.int32)], False, color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 3, color, -1)
        cv2.line(img, (lx, 15), (lx + 20, 15), color, 2)
        cv2.putText(img, name, (lx + 25, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1)
        lx += 30 + 9 * len(name)
    for e in range(0, total + 1, max(1, total // 10)):
        if e:
            cv2.putText(
                img, str(e), (X(e) - 6, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1
            )
    cv2.putText(img, "epoch", (x1 - 40, H - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
    return img


def progress_figure(run_dir: Path) -> np.ndarray | None:
    synth = _read_jsonl(run_dir / "metrics_synth.jsonl")
    if not synth:
        return None
    real = {m["epoch"]: m for m in _read_jsonl(run_dir / "metrics_real.jsonl")}
    cfg = (
        json.loads((run_dir / "config.json").read_text())
        if (run_dir / "config.json").exists()
        else {}
    )
    total = int(cfg.get("epochs", synth[-1]["epoch"]))
    epochs = [m["epoch"] for m in synth]
    stages = [m.get("stage", "?") for m in synth]
    get = lambda src, k: [src.get(e, {}).get(k, float("nan")) for e in epochs]  # noqa: E731
    acc = _panel(
        "exact match (%)  — background: curriculum stage A/B/C/D",
        [
            ("synthetic", [100 * m["exact"] for m in synth], (40, 150, 40)),
            ("real", [100 * v for v in get(real, "exact")], (220, 110, 0)),
            ("real per car", [100 * v for v in get(real, "exact_per_car")], (230, 170, 90)),
        ],
        epochs,
        stages,
        total,
        (0.0, 100.0),
        "{:.0f}",
    )
    losses = [m.get("loss", float("nan")) for m in synth]
    hi = max([v for v in losses if not math.isnan(v)] + [1.0])
    loss = _panel(
        "training loss",
        [("loss", losses, (60, 60, 200))],
        epochs,
        stages,
        total,
        (0.0, hi * 1.05),
        "{:.2f}",
    )
    return np.vstack([acc, loss])


def save_progress(run_dir: Path) -> Path | None:
    fig = progress_figure(Path(run_dir))
    if fig is None:
        return None
    out = Path(run_dir) / "progress.png"
    cv2.imwrite(str(out), cv2.cvtColor(fig, cv2.COLOR_RGB2BGR))
    return out


# --------------------------------------------------------------------------- #
# evaluate status
# --------------------------------------------------------------------------- #


def latest_run(paths: DataPaths) -> Path:
    runs = sorted(
        (p for p in (paths.root / "runs").glob("*") if (p / "config.json").exists()),
        key=lambda p: p.stat().st_mtime,
    )
    if not runs:
        raise FileNotFoundError(
            f"no runs in {paths.root / 'runs'} — start one with `evaluate train`"
        )
    return runs[-1]


def _hms(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    return (
        f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"
        if seconds >= 3600
        else f"{seconds // 60}m{seconds % 60:02d}s"
    )


def status_report(run_dir: Path) -> str:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    synth = _read_jsonl(run_dir / "metrics_synth.jsonl")
    real = {m["epoch"]: m for m in _read_jsonl(run_dir / "metrics_real.jsonl")}
    lines = [
        f"run     {run_dir.name}",
        f"corpus  {cfg['corpus_hash']}  ({cfg['train_size']} train / {cfg['val_size']} val / "
        f"{cfg['real_size']} real)   device {cfg['device']}",
        "",
        f"{'ep':>3} {'stg':>3} {'loss':>6} {'synth':>7} {'real':>7} {'cars':>7} "
        f"{'gap':>6} {'FA':>6}  sec",
    ]
    best = max(synth, key=lambda m: m["exact"])["epoch"] if synth else None
    for m in synth:
        r = real.get(m["epoch"], {})
        gap = 100 * (m["exact"] - r["exact"]) if r else float("nan")
        lines.append(
            f"{m['epoch']:>3} {m.get('stage', '?'):>3} {m.get('loss', float('nan')):6.3f} "
            f"{_pct(m['exact']):>7} {_pct(r.get('exact', float('nan'))):>7} "
            f"{_pct(r.get('exact_per_car', float('nan'))):>7} {gap:6.1f} "
            f"{_pct(r.get('false_accept', float('nan'))):>6} {m.get('seconds', 0):4.0f}"
            + ("  *best" if m["epoch"] == best else "")
        )
    st_path = run_dir / "status.json"
    if st_path.exists():
        st = json.loads(st_path.read_text())
        age = time.time() - st.get("updated", 0)
        lines.append("")
        state = st.get("state", "?")
        if state == "training" and "step" in st:
            lines.append(
                f"now     epoch {st['epoch']}/{st['epochs']} [{st.get('stage', '?')}] step "
                f"{st['step']}/{st['steps']}  loss {st.get('loss', 0):.3f}  "
                f"{st.get('samples_per_s', 0):.0f} samples/s  ETA {_hms(st.get('eta_s', 0))}"
            )
        else:
            lines.append(f"now     {state} (epoch {st.get('epoch', '?')}/{st.get('epochs', '?')})")
        if age > 120 and state not in ("done",) and not state.startswith("stopped"):
            lines.append(f"warning: no update for {_hms(age)} — is the run still going?")
    lines.append(f"\nfigures {run_dir / 'progress.png'}\n        {run_dir / 'attention.png'}")
    return "\n".join(lines)
