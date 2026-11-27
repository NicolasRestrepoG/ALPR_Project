"""The training loop end to end on a tiny corpus, plus its parts."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import torch

from alpr.data_sources.storage import DataPaths
from alpr.plates.labels import CHARSET, LabelError
from alpr.recognizer import train as T
from alpr.recognizer.data import (
    RealSet,
    load_corpus,
    parse_name,
    sampling_weights,
    stage_for,
)
from alpr.recognizer.evaluate import main
from alpr.recognizer.model import Recognizer
from alpr.recognizer.monitor import epoch_line, status_report
from alpr.synth.corpus import CorpusSpec, build_corpus

from ..synth.conftest import _glyph


@pytest.fixture(scope="module")
def corpus_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    paths = DataPaths(root).ensure()
    out = paths.assets_dir / "glyphs"
    out.mkdir(parents=True)
    entries = {}
    for c in CHARSET:
        img, origin = _glyph(c)
        cv2.imwrite(str(out / f"{c}.png"), img)
        entries[c] = {"file": f"{c}.png", "origin_mm": list(origin)}
    (out / "glyphs.json").write_text(json.dumps({"glyphs": entries}))
    (paths.assets_dir / "municipios.txt").write_text("MEDELLIN\n")
    rep = build_corpus(paths, CorpusSpec(size=40, seed=1), workers=1)
    return paths, rep


def tiny_cfg(**kw):
    base = dict(epochs=2, batch=8, device="cpu", val_fraction=0.25, eval_batch=16)
    return T.TrainConfig(**(base | kw))


def test_parse_name():
    assert parse_name("000012_particular_ABC123.png") == (12, "particular", "ABC123")
    assert parse_name("x/000013_ccpd_none.png") == (13, "ccpd", None)
    with pytest.raises(LabelError):
        parse_name("plate.png")


def test_load_corpus_split_is_fixed_and_labels_masked(corpus_root):
    paths, rep = corpus_root
    a = load_corpus(rep.path, val_fraction=0.25)
    b = load_corpus(rep.path, val_fraction=0.25)
    assert len(a.train) + len(a.val) == 40 and len(a.val) == 10
    assert np.array_equal(a.val.images, b.val.images)
    assert a.train.images.shape[1:] == (96, 192, 3) and a.train.images.dtype == np.uint8
    neg = ~a.train.positive
    assert (a.train.letters[neg] == 0).all() and (a.train.digits[neg] == 0).all()


def test_curriculum_stages_follow_the_plan_for_40_epochs():
    names = [stage_for(e, 40).name for e in range(1, 41)]
    assert names == ["A"] * 4 + ["B"] * 12 + ["C"] * 18 + ["D"] * 6
    assert stage_for(5, 40).severity_max == pytest.approx(0.15)
    assert stage_for(16, 40).severity_max == pytest.approx(0.70, abs=0.01)
    assert stage_for(20, 40).negatives == 0.12


def test_sampling_weights(corpus_root):
    _, rep = corpus_root
    tr = load_corpus(rep.path, val_fraction=0.25).train
    wa = sampling_weights(tr, stage_for(1, 40))
    assert wa.sum() == pytest.approx(1) and wa[~tr.positive].sum() == 0
    easy = tr.positive & (tr.severity <= 0.15)
    if easy.any():
        assert wa[~easy].sum() == pytest.approx(0)
    wc = sampling_weights(tr, stage_for(20, 40))
    if (~tr.positive).any():
        assert wc[~tr.positive].sum() == pytest.approx(0.12)
    loss = np.where(tr.positive, np.arange(len(tr), dtype=float), np.nan)
    wd = sampling_weights(tr, stage_for(40, 40), loss)
    hardest = int(np.nanargmax(loss))
    assert wd[hardest] > np.median(wd[tr.positive])


def test_negative_character_losses_are_masked():
    torch.manual_seed(0)
    out = Recognizer()(torch.randn(4, 3, 96, 192))
    cfg = T.TrainConfig()
    positive = torch.tensor([True, True, False, False])
    zeros = torch.zeros(4, 3, dtype=torch.long)
    _, per_a = T.compute_loss(out, zeros, zeros, positive, cfg, torch.tensor(1.0))
    _, per_b = T.compute_loss(out, zeros + 5, zeros + 5, positive, cfg, torch.tensor(1.0))
    assert per_a[2:].abs().sum() == 0 and per_b[2:].abs().sum() == 0  # labels never read
    assert not torch.allclose(per_a[:2], per_b[:2])


def test_ema_warms_up():
    m = torch.nn.Linear(2, 2)
    ema = T.EMA(m, 0.999)
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)  # decay (1 + 1) / (10 + 1) ≈ 0.18: mostly the new weights
    assert torch.allclose(ema.model.weight, m.weight, atol=0.25)


def test_selection_reads_only_synthetic_metrics():
    hist = [{"epoch": 1, "exact": 0.5}, {"epoch": 2, "exact": 0.9}, {"epoch": 3, "exact": 0.9}]
    assert T.select_best(hist) == 2  # ties keep the earlier epoch
    import inspect

    src = inspect.getsource(T.select_best)
    assert "real" not in src.split('"""')[-1]  # the body never touches real metrics


def test_full_run_writes_everything_and_resumes(corpus_root):
    paths, rep = corpus_root
    tr = T.Trainer(
        tiny_cfg(corpus=rep.hash, name="run1"), paths, log=lambda s: None, progress=False
    )
    tr.corpus = load_corpus(rep.path, val_fraction=0.25)
    v = tr.corpus.val
    tr.real = RealSet(
        v.images, v.letters, v.digits, v.positive, v.classes, v.texts, [str(t) for t in v.texts]
    )  # stand-in gauge
    run = tr.run()
    for f in (
        "config.json",
        "log.txt",
        "metrics_synth.jsonl",
        "metrics_real.jsonl",
        "status.json",
        "progress.png",
        "attention.png",
        "attention.json",
        "last.pt",
        "best.pt",
    ):
        assert (run / f).exists(), f
    synth = [json.loads(x) for x in (run / "metrics_synth.jsonl").read_text().splitlines()]
    assert [m["epoch"] for m in synth] == [1, 2]
    assert json.loads((run / "config.json").read_text())["corpus_hash"] == rep.hash
    assert json.loads((run / "status.json").read_text())["state"] == "done"
    text = (run / "log.txt").read_text()
    assert "synth" in text and "real" in text and "gap" in text
    model = T.load_checkpoint(run / "best.pt")
    assert len(model.read(v.images[0]).plate) == 6
    report = status_report(run)
    assert "corpus" in report and "*best" in report


def test_an_interrupted_run_resumes_where_it_stopped(corpus_root, monkeypatch):
    paths, rep = corpus_root
    corpus = load_corpus(rep.path, val_fraction=0.25)
    original = T.Trainer.train_epoch

    def interrupt_at_2(self, epoch):
        if epoch == 2:
            raise KeyboardInterrupt
        return original(self, epoch)

    monkeypatch.setattr(T.Trainer, "train_epoch", interrupt_at_2)
    tr = T.Trainer(
        tiny_cfg(corpus=rep.hash, name="interrupted"), paths, log=lambda s: None, progress=False
    )
    tr.corpus = corpus
    with pytest.raises(KeyboardInterrupt):
        tr.run()
    run = tr.run_dir
    monkeypatch.setattr(T.Trainer, "train_epoch", original)
    tr2 = T.Trainer(tiny_cfg(epochs=99), paths, log=lambda s: None, progress=False)
    tr2.corpus = corpus
    tr2.run(resume=run)
    assert tr2.cfg.epochs == 2  # the saved schedule, not the new flag
    synth = [json.loads(x) for x in (run / "metrics_synth.jsonl").read_text().splitlines()]
    assert [m["epoch"] for m in synth] == [1, 2]
    assert "resumed" in (run / "log.txt").read_text()


def test_gate_stops_a_run_with_unordered_attention(corpus_root, monkeypatch):
    paths, rep = corpus_root
    monkeypatch.setattr(T, "peaks", lambda att: [2, 2, 10, 14, 18, 22])
    tr = T.Trainer(
        tiny_cfg(corpus=rep.hash, epochs=10, name="gated"),
        paths,
        log=lambda s: None,
        progress=False,
    )
    tr.corpus = load_corpus(rep.path, val_fraction=0.25)
    run = tr.run()
    synth = (run / "metrics_synth.jsonl").read_text().splitlines()
    assert len(synth) == 1  # stage A is epoch 1 of 10; stopped right after
    assert "GATE FAILED" in (run / "log.txt").read_text()
    assert json.loads((run / "status.json").read_text())["state"].startswith("stopped")


def test_epoch_line_format():
    synth = {
        "epoch": 3,
        "stage": "B",
        "severity_max": 0.3,
        "loss": 1.2,
        "exact": 0.9,
        "char": 0.98,
        "true_accept": 0.97,
        "false_accept": 0.05,
        "seconds": 30,
    }
    real = {
        "exact": 0.6,
        "char": 0.9,
        "exact_per_car": 0.55,
        "true_accept": 0.9,
        "false_accept": 0.1,
    }
    line = epoch_line(synth, real, [2, 6, 10, 14, 18, 22], best=True)
    assert "synth 90.0%" in line and "real 60.0%" in line and "gap 30.0" in line
    assert line.endswith("*") and "ok" in line


def test_cli_train_and_status(corpus_root, monkeypatch, capsys):
    paths, rep = corpus_root
    monkeypatch.setenv("ALPR_DATA_ROOT", str(paths.root))
    monkeypatch.setattr(T.TrainConfig, "__init__", _with_val(T.TrainConfig.__init__))
    assert (
        main(
            [
                "train",
                "--epochs",
                "1",
                "--batch",
                "8",
                "--device",
                "cpu",
                "--quiet",
                "--name",
                "cli",
                "--corpus",
                rep.hash[:6],
            ]
        )
        == 0
    )
    assert "run directory" in capsys.readouterr().out
    assert main(["status"]) == 0
    assert "cli" in capsys.readouterr().out


def _with_val(init):
    def wrapped(self, *a, **k):
        init(self, *a, **k)
        self.val_fraction = 0.25
        self.eval_batch = 16

    return wrapped


def test_status_without_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ALPR_DATA_ROOT", str(tmp_path))
    assert main(["status"]) == 1
    assert "evaluate train" in capsys.readouterr().err


def test_inputs_are_contiguous_nchw():
    """A permuted (channels-last) input runs every convolution ~35% slower on MPS."""
    imgs = np.zeros((2, 96, 192, 3), np.uint8)
    x = T.to_input(imgs, torch.device("cpu"))
    assert x.shape == (2, 3, 96, 192) and x.is_contiguous()
    from alpr.recognizer.model import preprocess

    assert preprocess(imgs).is_contiguous()
