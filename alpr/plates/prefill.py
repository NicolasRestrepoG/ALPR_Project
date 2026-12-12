"""Pre-filled labels for a source whose index carries auto-read text and character
boxes (Roboflow `placas-colombianas`, Sprint 5.1).

Three jobs:

* **Corners from character boxes.** The six character cells sit at known places on
  an MT-001 plate. The row of box centres gives the plate's rotation and horizontal
  scale; the box heights give its vertical scale (the images were stretched, not
  scaled, to 416 x 416, so the two differ). No perspective: these are frontal
  close-ups turned in-plane. `rms_mm` is how far the centres sit from the fitted
  row, in plate millimetres — a large one means a box is misplaced.
* **Car groups.** Each original photo appears about three times (Roboflow
  augmentation). Images are grouped by their auto-read text; a pattern with `?`
  joins the one clean reading it matches, when there is exactly one.
* **Measuring the estimate.** Once photos are verified by hand, the estimated
  corners are compared with the corrected ones (error as % of plate width). That
  number decides whether the copies of a verified car may train on estimated
  corners (the `auto_text_ok` tier), instead of every copy being clicked by hand.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from alpr.data_sources.base import Box, PlateType
from alpr.data_sources.charboxes import matches
from alpr.data_sources.storage import DataPaths
from alpr.plates.geometry import MT001, PlateGeometry
from alpr.plates.labels import (
    AUTO_CHECK_TAG,
    AUTO_TAG,
    AUTO_TEXT_OK_TAG,
    Item,
    LabelError,
    LabelStore,
    is_verified,
    labels_path,
    list_items,
)
from alpr.plates.rectify import RectifyError

#: Above this similarity-fit residual the estimated corners are not offered.
MAX_FIT_RMS_MM = 6.0

#: Character height as photographed: 80 mm cell plus the ~5 mm emboss extension.
PHOTO_CHAR_H_MM = 85.0


@dataclass(frozen=True, slots=True)
class CornerEstimate:
    corners: list[tuple[float, float]]  # TL, TR, BR, BL in image pixels
    rms_mm: float  # residual of the character centres along the row
    px_per_mm: tuple[float, float]  # (along the row, across it)
    angle_deg: float


def estimate_corners(char_boxes: Sequence[Box], geometry: PlateGeometry = MT001) -> CornerEstimate:
    """Plate corners from the six character boxes, left to right.

    The images were stretched to 416 x 416 before being rotated, so the plate maps
    in as `p = R(θ) · diag(sx, sy) · m + t`: θ and sx come from a line through the
    character centres, sy from the box heights (an axis-aligned box around a glyph
    of sx·w by sy·h turned by θ is sx·w|sin θ| + sy·h|cos θ| tall).
    """
    if len(char_boxes) != 6:
        raise LabelError(f"need 6 character boxes, got {len(char_boxes)}")
    cells = geometry.char_boxes()
    mm_x = np.array([c.center[0] for c in cells], float)
    px = np.array([b.center for b in char_boxes], float)
    # Direction of the row: principal axis of the centres, pointing left → right.
    centred = px - px.mean(0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    u = vt[0] * (1 if vt[0][0] >= 0 else -1)
    theta = math.atan2(u[1], u[0])
    along = centred @ u
    mx = mm_x - mm_x.mean()
    sx = float((along * mx).sum() / (mx**2).sum())
    if sx <= 0:
        raise LabelError("degenerate character layout")
    residual = along - sx * mx
    across = centred @ np.array([-u[1], u[0]])
    rms_mm = float(np.sqrt((residual**2 + across**2).mean()) / sx)
    c, s = abs(math.cos(theta)), abs(math.sin(theta))
    heights = np.array([b.height for b in char_boxes], float)
    sy = float(np.median((heights - sx * geometry.char_w * s) / (PHOTO_CHAR_H_MM * max(c, 1e-6))))
    if sy <= 0:
        raise LabelError("character boxes too flat for their rotation")
    # Centre of the photographed glyphs in plate millimetres (emboss shifts it down).
    centre_mm = np.array([mm_x.mean(), geometry.char_top + PHOTO_CHAR_H_MM / 2])
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    scale = np.diag([sx, sy])
    w, h = geometry.plate_w, geometry.plate_h
    outline = np.array([[0, 0], [w, 0], [w, h], [0, h]], float) - centre_mm
    corners = (rot @ scale @ outline.T).T + px.mean(0)
    return CornerEstimate(
        [(float(x), float(y)) for x, y in corners], rms_mm, (sx, sy), math.degrees(theta)
    )


def char_boxes_of(item: Item) -> list[Box]:
    chars = (item.record.extra or {}).get("chars") if item.record else None
    return [Box(*c[1:5]) for c in chars or []]


def autoread(item: Item) -> tuple[str | None, str]:
    extra = (item.record.extra or {}) if item.record else {}
    return extra.get("autoread"), extra.get("autoread_status", "unreadable")


def car_groups(items: Iterable[Item]) -> dict[str, str]:
    """Item key → car group: the clean reading it belongs to, or its own pattern."""
    items = list(items)
    clean = {p for it in items if (p := autoread(it)[0]) and "?" not in p}
    out = {}
    for it in items:
        pattern = autoread(it)[0]
        if pattern is None:
            continue
        if "?" in pattern:
            hits = [c for c in clean if matches(pattern, c)]
            out[it.key] = hits[0] if len(hits) == 1 else pattern
        else:
            out[it.key] = pattern
    return out


@dataclass
class PrefillReport:
    written: int = 0
    to_check: int = 0
    kept: int = 0  # already labelled (verified or pre-filled): untouched
    no_text: int = 0
    bad_fit: int = 0
    rms_mm: list[float] = field(default_factory=list)


def prefill(paths: DataPaths, source: str) -> PrefillReport:
    """Write `auto` labels for every readable item that has no label yet."""
    store = LabelStore(labels_path(paths, source))
    report = PrefillReport()
    for item in list_items(paths, source, order="name"):
        if item.key in store:
            report.kept += 1
            continue
        pattern, status = autoread(item)
        boxes = char_boxes_of(item)
        if pattern is None or len(boxes) != 6:
            report.no_text += 1
            continue
        try:
            est = estimate_corners(boxes)
            if est.rms_mm > MAX_FIT_RMS_MM:
                raise LabelError(f"fit residual {est.rms_mm:.1f} mm")
            tags = [AUTO_TAG] + ([AUTO_CHECK_TAG] if status == "check" else [])
            store.put(
                item.key,
                plate=pattern.replace("?", "0"),
                plate_type=PlateType.PARTICULAR,
                corners=est.corners,
                tags=tags,
            )
        except (LabelError, RectifyError):
            report.bad_fit += 1
            continue
        report.written += 1
        report.to_check += status == "check"
        report.rms_mm.append(est.rms_mm)
    return report


def propagate_text(store: LabelStore, items: Sequence[Item], key: str) -> int:
    """After `key` is verified, give its car's other pre-filled photos the verified
    text and the `auto_text_ok` tag (corners stay estimated). Returns how many."""
    label = store.get(key)
    if label is None or not is_verified(label) or not label.plate:
        return 0
    groups = car_groups(items)
    group = groups.get(key)
    if group is None:
        return 0
    changed = 0
    for it in items:
        if it.key == key or groups.get(it.key) != group:
            continue
        other = store.get(it.key)
        if other is None or is_verified(other):
            continue
        tags = (set(other.tags) - {AUTO_CHECK_TAG}) | {AUTO_TAG, AUTO_TEXT_OK_TAG}
        store.put(
            it.key,
            plate=label.plate,
            plate_type=label.plate_type,
            corners=other.corners,
            tags=tags,
        )
        changed += 1
    return changed


@dataclass(frozen=True, slots=True)
class Agreement:
    n: int
    mean_pct: float  # mean corner error, % of plate width
    p95_pct: float
    text_fixed: int  # verified plates whose text differs from the auto-read


def corner_agreement(paths: DataPaths, source: str) -> Agreement | None:
    """Estimated vs hand-corrected corners, over the photos verified so far."""
    store = LabelStore(labels_path(paths, source))
    errs, fixed, n = [], 0, 0
    for item in list_items(paths, source, order="name"):
        label = store.get(item.key)
        boxes = char_boxes_of(item)
        if label is None or not is_verified(label) or not label.corners or len(boxes) != 6:
            continue
        if label.tags and any(t.startswith("rot") for t in label.tags):
            continue  # a turned photo's corners live in another frame
        est = estimate_corners(boxes)
        tl, tr, _, _ = label.corners
        width = math.dist(tl, tr)
        pairs = zip(est.corners, label.corners, strict=True)
        errs.extend(math.dist(a, b) / width * 100 for a, b in pairs)
        pattern = autoread(item)[0]
        fixed += bool(label.plate and pattern and not matches(pattern, label.plate))
        n += 1
    if not n:
        return None
    arr = np.array(errs)
    return Agreement(n, float(arr.mean()), float(np.percentile(arr, 95)), fixed)


def car_first_order(items: Sequence[Item], store: LabelStore, known: set[str]) -> list[Item]:
    """Open items first; within them, one photo of each car never labelled anywhere,
    then the other photos, then cars labelled elsewhere, then the unreadable."""
    groups = car_groups(items)
    verified_groups = {
        groups[it.key]
        for it in items
        if it.key in groups and (lb := store.get(it.key)) is not None and is_verified(lb)
    }
    seen: defaultdict[str, int] = defaultdict(int)
    ranked = []
    for it in sorted(items, key=lambda i: i.key):
        lb = store.get(it.key)
        done = lb is not None and is_verified(lb)
        group = groups.get(it.key)
        if group is None:
            rank = (int(done), 3, 0)
        else:
            elsewhere = any(matches(group, k) for k in known) if "?" in group else group in known
            copy = seen[group]
            seen[group] += 1
            first = 0 if copy == 0 and group not in verified_groups else 1
            rank = (int(done), 2 if elsewhere else first, copy)
        ranked.append((rank, it.key, it))
    ranked.sort(key=lambda r: (r[0], r[1]))
    return [it for _, _, it in ranked]
