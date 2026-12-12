"""Two labelled sources and a frozen CO-test, for the pre-fill, app and split tests.

rf  (a normal labelled source; frozen as CO-test)
    t1, t2   car TST111 — the CO-test car (two different photos)
    g1       car TRN222, glyph_source — kept out of CO-test, so a CO-train car

pc  (pre-filled, like placas-colombianas: auto-read text + character boxes)
    p1, p2   car NEW333 — p1 verified by hand, p2 a pre-filled copy
    p3       read "TST11?" — could be the CO-test car
    p4       read "UNL444" — never verified: CO-unlab
    p5       car TST111, verified — a CO-test car photographed again
    p6       no reading
"""

from __future__ import annotations

import cv2
import numpy as np

from alpr.data_sources.base import Box, PlateType, Record, write_jsonl
from alpr.data_sources.storage import DataPaths
from alpr.plates.geometry import MT001
from alpr.plates.labels import AUTO_TAG, LabelStore, labels_path
from alpr.plates.testset import freeze

SIZE = (400, 300)
QUAD = [(60.0, 80.0), (340.0, 80.0), (340.0, 220.0), (60.0, 220.0)]


def scene(seed: int) -> np.ndarray:
    """A distinct blocky image per seed (distinct perceptual hashes)."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (6, 8, 3), dtype=np.uint8)
    return cv2.resize(small, SIZE, interpolation=cv2.INTER_NEAREST)


def char_boxes_for(
    theta_deg: float = 0.0,
    sx: float = 0.8,
    sy: float = 1.4,
    centre=(200.0, 140.0),
) -> list[Box]:
    """Axis-aligned boxes around the six glyphs of a plate mapped into an image by
    `p = R(θ) · diag(sx, sy) · (m − c) + centre`, glyphs 85 mm tall as photographed."""
    th = np.radians(theta_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    cells = MT001.char_boxes()
    c = np.array([np.mean([r.center[0] for r in cells]), MT001.char_top + 42.5])
    out = []
    for r in cells:
        x0, y0 = r.x, MT001.char_top
        pts = np.array([[x0, y0], [x0 + r.w, y0], [x0 + r.w, y0 + 85], [x0, y0 + 85]], float)
        img = (rot @ np.diag([sx, sy]) @ (pts - c).T).T + centre
        out.append(Box(*img.min(0), *img.max(0)))
    return out


def true_corners(theta_deg=0.0, sx=0.8, sy=1.4, centre=(200.0, 140.0)) -> np.ndarray:
    th = np.radians(theta_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    cells = MT001.char_boxes()
    c = np.array([np.mean([r.center[0] for r in cells]), MT001.char_top + 42.5])
    w, h = MT001.plate_w, MT001.plate_h
    outline = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    return (rot @ np.diag([sx, sy]) @ (outline - c).T).T + centre


def _write(paths: DataPaths, source: str, name: str, seed: int) -> str:
    raw = paths.raw(source)
    raw.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(raw / f"{name}.png"), cv2.cvtColor(scene(seed), cv2.COLOR_RGB2BGR))
    return f"raw/{source}/{name}.png"


def build_study(tmp_path) -> DataPaths:
    paths = DataPaths(tmp_path).ensure()

    # rf: labelled normally, frozen as CO-test
    rf = [("t1", "TST111", ()), ("t2", "TST111", ()), ("g1", "TRN222", ("glyph_source",))]
    write_jsonl(
        paths.index("rf"),
        [
            Record(source="rf", image_path=_write(paths, "rf", n, i), license_key="cc-by-4.0")
            for i, (n, _, _) in enumerate(rf)
        ],
    )
    store = LabelStore(labels_path(paths, "rf"))
    for n, plate, tags in rf:
        store.put(
            f"raw/rf/{n}.png", plate=plate, plate_type=PlateType.PARTICULAR, corners=QUAD, tags=tags
        )
    freeze(paths, ["rf"])

    # pc: pre-filled source
    boxes = [[29, *b.as_list()] for b in char_boxes_for()]
    pc = [
        ("p1", "NEW333", "ok"),
        ("p2", "NEW333", "ok"),
        ("p3", "TST11?", "check"),
        ("p4", "UNL444", "ok"),
        ("p5", "TST111", "ok"),
        ("p6", None, "unreadable"),
    ]
    write_jsonl(
        paths.index("pc"),
        [
            Record(
                source="pc",
                image_path=_write(paths, "pc", n, 10 + i),
                license_key="cc-by-4.0",
                box=Box(40, 60, 360, 240),
                tags=("grayscale",),
                extra={
                    "autoread": read,
                    "autoread_status": status,
                    "check": [5] if status == "check" else [],
                    "chars": boxes if read else [],
                },
            )
            for i, (n, read, status) in enumerate(pc)
        ],
    )
    return paths


def label_pc(paths: DataPaths) -> LabelStore:
    """The pc labels after some review: p1 and p5 verified, p2/p3/p4 pre-filled."""
    store = LabelStore(labels_path(paths, "pc"))
    for n, plate, tags in [
        ("p1", "NEW333", ()),
        ("p2", "NEW333", (AUTO_TAG, "auto_text_ok")),
        ("p3", "TST110", (AUTO_TAG, "auto_check")),
        ("p4", "UNL444", (AUTO_TAG,)),
        ("p5", "TST111", ()),
    ]:
        store.put(
            f"raw/pc/{n}.png", plate=plate, plate_type=PlateType.PARTICULAR, corners=QUAD, tags=tags
        )
    return store
