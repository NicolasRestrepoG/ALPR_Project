"""Training data: the synthetic corpus, the real test set, and the curriculum.

**Corpus.** Every crop of a `data/corpus/<hash>/` directory is decoded once into a
uint8 array in memory (20k crops ≈ 1.1 GB): batches are then just indexing, and
normalisation happens on the training device. Labels come from the filename
(`<index>_<class>_<text|none>.png`, plan §3.2); severity from `labels.jsonl`. A fixed
2% slice is held out as the synthetic validation split — the only metric checkpoint
selection may read.

**Real set.** The frozen provisional test set, rectified from its labelled corners
exactly as the detector's output will be. A read-only gauge: it is evaluated every
epoch and never used to choose anything.

**Curriculum** (plan §9.5): sampling weights over the corpus's per-sample severity,
not regenerated data.

    stage  share of epochs   severity            negatives
    A      first 10%         <= 0.15             0%      establish attention alignment
    B      to 40%            0.15 -> 0.75 ramp   6%      main learning
    C      to 85%            all                 12%     operating distribution
    D      rest              all, hardest 20%    12%     tail hardening (by last loss)
                             weighted x4

The plan also ramps corner jitter by stage. Here jitter is baked into each crop at
generation and grows with its severity, so the severity ramp carries it.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from alpr.data_sources.storage import DataPaths
from alpr.plates.geometry import CANONICAL_SIZE
from alpr.plates.labels import LabelError
from alpr.recognizer.model import DIGITS, LETTERS

FILENAME = re.compile(r"^(\d+)_([a-z]+)_([A-Z0-9]+|none)\.png$")
POSITIVE = "particular"
VAL_FRACTION = 0.02


def parse_name(name: str) -> tuple[int, str, str | None]:
    m = FILENAME.match(Path(name).name)
    if not m:
        raise LabelError(f"not a corpus filename: {name!r}")
    idx, cls, text = m.groups()
    return int(idx), cls, None if text == "none" else text


def _encode(texts: list[str | None], positive: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    letters = np.zeros((len(texts), 3), np.int64)
    digits = np.zeros((len(texts), 3), np.int64)
    for i, (t, pos) in enumerate(zip(texts, positive, strict=True)):
        if pos and t:
            letters[i] = [LETTERS.index(c) for c in t[:3]]
            digits[i] = [DIGITS.index(c) for c in t[3:]]
    return letters, digits


def _read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[:2] != (CANONICAL_SIZE[1], CANONICAL_SIZE[0]):
        raise LabelError(f"bad corpus image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@dataclass
class Split:
    images: np.ndarray  # (N, 96, 192, 3) uint8
    letters: np.ndarray  # (N, 3) int64 — zeros on negatives (masked)
    digits: np.ndarray  # (N, 3) int64
    positive: np.ndarray  # (N,) bool — only "particular" is a readable, valid plate
    classes: np.ndarray  # (N,) str
    severity: np.ndarray  # (N,) float32
    texts: list[str | None]

    def __len__(self) -> int:
        return len(self.positive)


@dataclass
class CorpusData:
    path: Path
    hash: str
    train: Split
    val: Split


def resolve_corpus(paths: DataPaths, corpus: str | None) -> Path:
    """A hash (or prefix) under data/corpus, a path, or None for the newest one."""
    root = paths.corpus_dir
    if corpus and Path(corpus).is_dir():
        return Path(corpus)
    done = sorted(
        (p for p in root.glob("*") if (p / "DONE").exists()), key=lambda p: p.stat().st_mtime
    )
    if not done:
        raise LabelError(f"no finished corpus in {root} — run `generate corpus`")
    if corpus is None:
        return done[-1]
    hits = [p for p in done if p.name.startswith(corpus)]
    if len(hits) != 1:
        raise LabelError(f"corpus {corpus!r} matches {len(hits)} corpora in {root}")
    return hits[0]


def load_corpus(path: Path, *, val_fraction: float = VAL_FRACTION, workers: int = 8) -> CorpusData:
    path = Path(path)
    if not (path / "DONE").exists():
        raise LabelError(f"{path} is not a finished corpus")
    labels = [json.loads(line) for line in (path / "labels.jsonl").read_text().splitlines()]
    severity = {lb["index"]: float(lb["severity"]) for lb in labels}
    files = sorted((path / "images").glob("*.png"))
    parsed = [parse_name(f.name) for f in files]
    with ThreadPoolExecutor(workers) as pool:
        images = np.stack(list(pool.map(_read_rgb, files)))
    classes = np.array([c for _, c, _ in parsed])
    texts = [t for _, _, t in parsed]
    positive = classes == POSITIVE
    letters, digits = _encode(texts, positive)
    sev = np.array([severity[i] for i, _, _ in parsed], np.float32)
    # Fixed held-out slice: every 1/val_fraction-th index, independent of any seed.
    step = max(2, round(1 / val_fraction))
    is_val = np.array([i % step == step - 1 for i, _, _ in parsed])

    def take(mask: np.ndarray) -> Split:
        idx = np.nonzero(mask)[0]
        return Split(
            images[idx],
            letters[idx],
            digits[idx],
            positive[idx],
            classes[idx],
            sev[idx],
            [texts[k] for k in idx],
        )

    return CorpusData(path, path.name, take(~is_val), take(is_val))


@dataclass
class RealSet:
    images: np.ndarray
    letters: np.ndarray
    digits: np.ndarray
    positive: np.ndarray
    classes: np.ndarray  # particular / publico / moto
    plates: list[str | None]
    groups: list[str]  # one per car

    def __len__(self) -> int:
        return len(self.positive)


def load_real(paths: DataPaths, name: str = "provisional") -> RealSet:
    """The frozen test set, rectified from its labelled corners (rotation applied)."""
    from alpr.plates.rectify import rectify
    from alpr.plates.testset import entry_image, load_entries

    entries = [e for e in load_entries(paths, name) if e.corners]
    images = np.stack(
        [rectify(entry_image(paths, e, name), e.corners, CANONICAL_SIZE) for e in entries]
    )
    classes = np.array([e.plate_type for e in entries])
    positive = classes == POSITIVE
    plates = [e.plate for e in entries]
    letters, digits = _encode(plates, positive)
    return RealSet(images, letters, digits, positive, classes, plates, [e.group for e in entries])


# --------------------------------------------------------------------------- #
# Curriculum
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Stage:
    name: str
    severity_max: float
    negatives: float
    hard_boost: bool = False


def stage_for(epoch: int, epochs: int) -> Stage:
    """The plan's four stages, scaled to `epochs` (1-based epoch)."""
    f = (epoch - 1) / max(epochs, 1)
    a_end, b_end, c_end = 0.10, 0.40, 0.85
    if f < a_end:
        return Stage("A", 0.15, 0.0)
    if f < b_end:
        t = (f - a_end) / (b_end - a_end)
        return Stage("B", 0.15 + (0.75 - 0.15) * t, 0.06)
    if f < c_end:
        return Stage("C", 1.0, 0.12)
    return Stage("D", 1.0, 0.12, hard_boost=True)


def sampling_weights(split: Split, stage: Stage, last_loss: np.ndarray | None = None) -> np.ndarray:
    """Per-sample probabilities for one epoch of draws with replacement."""
    pos = split.positive
    eligible = pos & (split.severity <= stage.severity_max + 1e-6)
    if not eligible.any():  # tiny corpora: fall back to the easiest half
        eligible = pos & (split.severity <= np.median(split.severity[pos]))
    w = eligible.astype(np.float64)
    if stage.hard_boost and last_loss is not None:
        seen = np.isfinite(last_loss) & eligible
        if seen.any():
            cut = np.quantile(last_loss[seen], 0.8)
            w[seen & (last_loss >= cut)] *= 4.0
    w /= w.sum()
    neg = ~pos
    if stage.negatives > 0 and neg.any():
        w = w * (1 - stage.negatives)
        w[neg] = stage.negatives / neg.sum()
    return w / w.sum()
