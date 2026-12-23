"""The study's real-Colombian splits (Sprint 5.1): CO-train, CO-unlab and CO-test.

Every comparison in the study rests on one guarantee: **no car crosses from a
training pool to the test set**. Cars, not photos — the Roboflow sets photograph
the same car many times, and `placas-colombianas` holds about three augmented copies
of each photo. So:

* **CO-test** is a frozen set (`annotate freeze`), referenced by name and by the
  digest of its `SHA256SUMS`. Splits built against one version of a test set refuse
  to be used against another.
* **CO-train** holds verified labels of readable plates from every labelled source —
  particular plates, and trailer plates (R/S and five digits: the same yellow plate,
  useful character data for a sequence reader, though never in CO-test) — minus any
  plate string in CO-test, any photo that *is* a CO-test photo, and any photo whose
  perceptual hash is within a few bits of one (the same photo re-encoded
  or re-uploaded). Two tiers: `verified` (text and corners by hand) and
  `text_verified` (text confirmed on another photo of the car, corners estimated
  from the character boxes). Every entry carries its `plate_type`, so a model that
  reads only LLLDDD filters to particular plates; car counts are of particular plates.
* **CO-unlab** holds photos whose text no one has confirmed, for unsupervised
  adaptation. Only photos with an auto-read pattern are admitted, and none whose
  pattern could match a CO-test plate (`?` matches anything) — a photo that might be
  a test car is left out rather than risked. Corners are estimated.

Layout:

    data/study/splits/<name>/
    ├── co_train.jsonl, co_unlab.jsonl    one entry per photo
    ├── splits.json                       counts, sources, the CO-test reference
    ├── README.txt
    └── SHA256SUMS

A split is never rewritten in place; `replace_reason` moves the old one aside, as
with frozen test sets.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from alpr.data_sources.base import PlateType
from alpr.data_sources.charboxes import matches
from alpr.data_sources.storage import DataPaths, sha256_file
from alpr.plates.labels import (
    AUTO_TEXT_OK_TAG,
    LabelError,
    LabelStore,
    is_verified,
    list_items,
    rotation_of,
)
from alpr.plates.rectify import load_image
from alpr.plates.testset import (
    NEAR_DUPLICATE_BITS,
    SUMS_NAME,
    _hamming,
    dhash,
    frozen_dir,
    load_entries,
)

SPLITS_DIR = "study/splits"
TRAIN_NAME = "co_train.jsonl"
UNLAB_NAME = "co_unlab.jsonl"
META_NAME = "splits.json"


class SplitError(LabelError):
    """A split that is missing, already exists, or leaks a test car."""


@dataclass(frozen=True, slots=True)
class SplitEntry:
    split: str  # "train" | "unlab"
    source: str
    key: str
    image_path: str  # relative to the data root
    plate: str | None  # None in CO-unlab
    pattern: str | None  # auto-read pattern (CO-unlab, and pre-filled sources)
    plate_type: str
    corners: list[list[float]]  # TL/TR/BR/BL in the frame after rotation
    tags: list[str]
    group: str  # "plate:<text>" in CO-train, "read:<pattern>" in CO-unlab
    tier: str  # "verified" | "text_verified" | "estimated"
    grayscale: bool
    dhash: str


@dataclass
class SplitReport:
    path: Path
    test_name: str
    test_cars: int = 0
    train: int = 0
    train_cars: int = 0
    train_by_tier: dict[str, int] = field(default_factory=dict)
    train_by_source: dict[str, int] = field(default_factory=dict)
    unlab: int = 0
    excluded_test_car: int = 0
    excluded_test_photo: int = 0
    train_by_type: dict[str, int] = field(default_factory=dict)
    excluded_not_readable: int = 0
    unlab_excluded_maybe_test: int = 0
    unlab_excluded_no_read: int = 0
    problems: list[str] = field(default_factory=list)


#: Plate types whose text trains a reader. CO-test holds particular plates only.
TRAIN_TYPES = frozenset({PlateType.PARTICULAR, PlateType.TRAILER})


def splits_dir(paths: DataPaths, name: str) -> Path:
    return paths.root / SPLITS_DIR / name


def test_digest(paths: DataPaths, test_name: str) -> str:
    return hashlib.sha256((frozen_dir(paths, test_name) / SUMS_NAME).read_bytes()).hexdigest()[:16]


def _sources(paths: DataPaths) -> list[str]:
    """Every labelled source except own photos, which are reserved for testing."""
    return sorted(p.stem for p in (paths.root / "labels").glob("*.csv"))


def collect(
    paths: DataPaths, test_name: str = "provisional"
) -> tuple[list[SplitEntry], SplitReport]:
    """All CO-train and CO-unlab entries, with leakage filtered out."""
    from alpr.plates.prefill import autoread, char_boxes_of, estimate_corners

    test = load_entries(paths, test_name)
    test_plates = {e.plate for e in test if e.plate}
    test_images = {e.image_path for e in test}
    test_hashes = [int(e.dhash, 16) for e in test]
    report = SplitReport(path=Path(), test_name=test_name)
    report.test_cars = len(
        {e.plate for e in test if e.plate and e.plate_type == PlateType.PARTICULAR.value}
    )

    def near_test(h: int) -> bool:
        return any(_hamming(h, t) <= NEAR_DUPLICATE_BITS for t in test_hashes)

    entries: list[SplitEntry] = []
    pending_unlab = []
    for source in _sources(paths):
        store = LabelStore(paths.root / "labels" / f"{source}.csv")
        for item in list_items(paths, source, order="name"):
            rec = item.record
            image_path = rec.image_path if rec else paths.relative(item.image)
            grayscale = bool(rec and "grayscale" in rec.tags)
            label = store.get(item.key)
            pattern = autoread(item)[0]
            tier = None
            if label is not None and is_verified(label):
                tier = "verified"
            elif label is not None and AUTO_TEXT_OK_TAG in label.tags:
                tier = "text_verified"
            if tier is None:
                pending_unlab.append((source, item, image_path, grayscale, label, pattern))
                continue
            if label.plate_type not in TRAIN_TYPES or not label.plate:
                report.excluded_not_readable += 1
                continue
            if label.plate in test_plates:
                report.excluded_test_car += 1
                continue
            if image_path in test_images:
                report.excluded_test_photo += 1
                continue
            h = dhash(load_image(item.image, rotation_of(label.tags)))
            if near_test(h):
                report.excluded_test_photo += 1
                continue
            entries.append(
                SplitEntry(
                    split="train",
                    source=source,
                    key=item.key,
                    image_path=image_path,
                    plate=label.plate,
                    pattern=pattern,
                    plate_type=label.plate_type.value,
                    corners=[list(p) for p in label.corners],
                    tags=list(label.tags),
                    group=f"plate:{label.plate}",
                    tier=tier,
                    grayscale=grayscale,
                    dhash=f"{h:016x}",
                )
            )

    train_plates = {e.plate for e in entries}
    for source, item, image_path, grayscale, label, pattern in pending_unlab:
        if pattern is None:
            report.unlab_excluded_no_read += 1
            continue
        if any(matches(pattern, p) for p in test_plates) or image_path in test_images:
            report.unlab_excluded_maybe_test += 1
            continue
        if any(matches(pattern, p) for p in train_plates):
            continue  # a training car: not unlabelled data
        boxes = char_boxes_of(item)
        if label is not None and label.corners:
            corners = [list(p) for p in label.corners]
        elif len(boxes) == 6:
            try:
                corners = [list(p) for p in estimate_corners(boxes).corners]
            except LabelError:
                continue
        else:
            continue
        h = dhash(load_image(item.image))
        if near_test(h):
            report.unlab_excluded_maybe_test += 1
            continue
        entries.append(
            SplitEntry(
                split="unlab",
                source=source,
                key=item.key,
                image_path=image_path,
                plate=None,
                pattern=pattern,
                plate_type=PlateType.UNKNOWN.value,
                corners=corners,
                tags=[],
                group=f"read:{pattern}",
                tier="estimated",
                grayscale=grayscale,
                dhash=f"{h:016x}",
            )
        )
    return entries, report


def audit(entries: list[SplitEntry], test_plates: set[str], test_images: set[str]) -> list[str]:
    """Leaks, as readable problems. Empty means the splits are clean."""
    problems = []
    for e in entries:
        if e.split == "train" and e.plate in test_plates:
            problems.append(f"train {e.source}/{e.key}: plate {e.plate} is a CO-test car")
        if e.split == "unlab" and any(matches(e.pattern or "", p) for p in test_plates):
            problems.append(f"unlab {e.source}/{e.key}: {e.pattern} may be a CO-test car")
        if e.image_path in test_images:
            problems.append(f"{e.split} {e.source}/{e.key}: photo is in CO-test")
    seen: dict[str, str] = {}
    for e in entries:
        other = seen.setdefault(e.image_path, e.split)
        if other != e.split:
            problems.append(f"{e.image_path} is in both {other} and {e.split}")
    return problems


def build(
    paths: DataPaths,
    *,
    name: str = "v1",
    test_name: str = "provisional",
    replace_reason: str | None = None,
) -> SplitReport:
    dest = splits_dir(paths, name)
    if dest.exists():
        if not replace_reason:
            raise SplitError(
                f"{dest} exists. Splits are never rewritten; pass --replace with a --reason "
                "(the old splits are kept aside)."
            )
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        dest.rename(dest.with_name(f"{name}.replaced-{stamp}"))
    entries, report = collect(paths, test_name)
    test = load_entries(paths, test_name)
    problems = audit(entries, {e.plate for e in test if e.plate}, {e.image_path for e in test})
    if problems:
        raise SplitError("splits leak CO-test:\n  " + "\n  ".join(problems[:20]))

    train = [e for e in entries if e.split == "train"]
    unlab = [e for e in entries if e.split == "unlab"]
    report.path = dest
    report.train = len(train)
    report.train_cars = len({e.plate for e in train if e.plate_type == PlateType.PARTICULAR})
    report.train_by_type = dict(Counter(e.plate_type for e in train))
    report.train_by_tier = dict(Counter(e.tier for e in train))
    report.train_by_source = dict(Counter(e.source for e in train))
    report.unlab = len(unlab)

    partial = dest.with_name(dest.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    for fname, rows in ((TRAIN_NAME, train), (UNLAB_NAME, unlab)):
        rows = sorted(rows, key=lambda e: (e.group, e.source, e.key))
        (partial / fname).write_text(
            "".join(json.dumps(asdict(e), sort_keys=True) + "\n" for e in rows)
        )
    meta = {
        "name": name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "test": {"name": test_name, "sums_digest": test_digest(paths, test_name)},
        "sources": _sources(paths),
        "train": report.train,
        "train_cars": report.train_cars,
        "train_by_tier": report.train_by_tier,
        "train_by_source": report.train_by_source,
        "train_by_type": report.train_by_type,
        "unlab": report.unlab,
        "test_cars": report.test_cars,
        "excluded": {
            "train_test_car": report.excluded_test_car,
            "train_test_photo": report.excluded_test_photo,
            "train_not_readable": report.excluded_not_readable,
            "unlab_maybe_test": report.unlab_excluded_maybe_test,
            "unlab_no_read": report.unlab_excluded_no_read,
        },
        "replaces": replace_reason,
    }
    (partial / META_NAME).write_text(json.dumps(meta, indent=2) + "\n")
    (partial / "README.txt").write_text(_readme(meta))
    sums = "".join(
        f"{sha256_file(partial / f)}  {f}\n" for f in (TRAIN_NAME, UNLAB_NAME, META_NAME)
    )
    (partial / SUMS_NAME).write_text(sums)
    partial.rename(dest)
    return report


def load(paths: DataPaths, name: str = "v1", *, check: bool = True) -> list[SplitEntry]:
    """Entries of a built split. With `check`, refuses a split whose files changed or
    whose CO-test is no longer the version it was built against."""
    root = splits_dir(paths, name)
    if not (root / META_NAME).exists():
        raise SplitError(f"no splits at {root} — run `annotate splits`")
    if check:
        problems = verify(paths, name)
        if problems:
            raise SplitError(f"splits {name} failed verification: " + "; ".join(problems))
    rows = []
    for fname in (TRAIN_NAME, UNLAB_NAME):
        rows += [SplitEntry(**json.loads(x)) for x in (root / fname).read_text().splitlines() if x]
    return rows


def verify(paths: DataPaths, name: str = "v1") -> list[str]:
    root = splits_dir(paths, name)
    meta = json.loads((root / META_NAME).read_text())
    problems = []
    for line in (root / SUMS_NAME).read_text().splitlines():
        digest, fname = line.split("  ", 1)
        if not (root / fname).exists() or sha256_file(root / fname) != digest:
            problems.append(f"{fname} changed since the splits were built")
    test_name = meta["test"]["name"]
    if test_digest(paths, test_name) != meta["test"]["sums_digest"]:
        problems.append(f"CO-test '{test_name}' is not the version these splits were built on")
    if not problems:
        test = load_entries(paths, test_name)
        entries = load(paths, name, check=False)
        problems += audit(entries, {e.plate for e in test if e.plate}, {e.image_path for e in test})
    return problems


def _readme(meta: dict) -> str:
    ex = meta["excluded"]
    tiers = ", ".join(f"{k} {v}" for k, v in sorted(meta["train_by_tier"].items()))
    by_src = "\n".join(f"  {k}: {v}" for k, v in sorted(meta["train_by_source"].items()))
    types = ", ".join(f"{k} {v}" for k, v in sorted(meta["train_by_type"].items()))
    return (
        f"Study splits '{meta['name']}' — built {meta['created']}\n\n"
        f"CO-test: frozen set '{meta['test']['name']}' (SHA256SUMS digest "
        f"{meta['test']['sums_digest']}), {meta['test_cars']} distinct particular cars.\n"
        f"CO-train: {meta['train']} photos, {meta['train_cars']} particular cars ({tiers}).\n"
        f"  by plate type: {types}\n"
        f"{by_src}\n"
        f"CO-unlab: {meta['unlab']} photos, corners estimated, text unconfirmed.\n\n"
        f"Excluded from CO-train: {ex['train_test_car']} photos of CO-test cars, "
        f"{ex['train_test_photo']} CO-test photos or near-copies, "
        f"{ex['train_not_readable']} of plate types that are not read.\n"
        f"Excluded from CO-unlab: {ex['unlab_maybe_test']} that could be CO-test cars, "
        f"{ex['unlab_no_read']} with no reading to check against CO-test.\n\n"
        "Rules: no car in more than one split; unsupervised methods read CO-unlab only;\n"
        "these files are checked against SHA256SUMS and the CO-test digest on load.\n"
        "Photos marked grayscale come from roboflow_placas_colombianas, which was\n"
        "uploaded pre-augmented (grayscale, equalised, noise, rotation, stretched).\n"
    )
