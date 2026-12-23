"""`annotate` — label plates by clicking four corners and typing the text.

    annotate serve <source>     open the labelling page in a browser (local only)
    annotate prefill <source>   pre-fill text + corners from character boxes, to verify
    annotate status <source>    progress, plate types, character coverage
    annotate splits             build the study's CO-train / CO-unlab splits (--check)
    annotate sheet <source>     contact sheet of rectified crops — the Sprint 2.1 check
    annotate measure <source>   measure the plate layout from labelled, rectified plates
    annotate freeze <source>... freeze the provisional test set (glyph-source cars excluded)
    annotate verify             recheck a frozen test set against its checksums
    annotate glyphs <source>... extract the 36 characters and the logo from glyph_source plates
    annotate render <PLATE>     draw a clean embossed plate from the glyphs
    annotate overlay <source>.. the Sprint 2.2 gate: rendered vs photographed landmarks

The page is served by the standard library on 127.0.0.1 and talks to nothing else.
It shows each plate zoomed to the source's box when there is one, a magnifier for
precise corner clicks, and — as soon as four corners are down — the rectified
192 x 96 crop with the MT-001 character cells drawn over it. A rotated, mirrored or
misaligned preview means a wrong click, and it is visible before the label is saved,
not three weeks later as a plateau in training.

A photo that arrives sideways (its EXIF orientation stripped before publication) is
turned upright with the rotate button first; the label then records the turn as a
`rot90` / `rot180` / `rot270` tag and its corners in the upright frame.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import webbrowser
from collections import OrderedDict
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from alpr.data_sources.base import PlateType
from alpr.data_sources.storage import DataPaths
from alpr.plates.geometry import CANONICAL_SIZE, MT001, PROVENANCE, PlateGeometry
from alpr.plates.glyphs import find_characters
from alpr.plates.labels import (
    AUTO_CHECK_TAG,
    AUTO_TAG,
    AUTO_TAGS,
    AUTO_TEXT_OK_TAG,
    KNOWN_TAGS,
    Item,
    LabelError,
    LabelStore,
    coverage,
    is_verified,
    labels_path,
    list_items,
    load_labelled_image,
    rotation_of,
    with_rotation,
    without_rotation,
)
from alpr.plates.rectify import (
    ROTATIONS,
    RectifyError,
    load_image,
    rectify,
    rotate_points,
    unrotate_points,
)

DEFAULT_PORT = 8765

#: Display sizing for the crop shown in the page. Small plates are upscaled so a
#: click lands within a fraction of a source pixel; huge ones are shrunk to fit.
DISPLAY_MAX = 1600
DISPLAY_MIN_W = 1000
MAX_UPSCALE = 4.0

#: Context around a source box, as a fraction of its width / height. Generous on
#: purpose: Roboflow boxes are often tight or slightly off, and the corners must be
#: the plate's, not the box's.
PAD_X = 0.30
PAD_Y = 0.70

PREVIEW_SCALE = 3


# --------------------------------------------------------------------------- #
# Application state
# --------------------------------------------------------------------------- #


class _LRU(OrderedDict):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.size = size

    def remember(self, key: Any, value: Any) -> Any:
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.size:
            self.popitem(last=False)
        return value


def known_plates(paths: DataPaths, exclude: str | None = None) -> set[str]:
    """Plates verified in every label file except `exclude`'s."""
    out: set[str] = set()
    for csv_path in sorted((paths.root / "labels").glob("*.csv")):
        if csv_path.stem == exclude:
            continue
        out |= {lb.plate for lb in LabelStore(csv_path).all() if lb.plate and is_verified(lb)}
    return out


class AnnotateApp:
    """Everything the HTTP handler needs, and nothing about HTTP."""

    def __init__(self, paths: DataPaths, source: str, *, order: str = "size") -> None:
        self.paths = paths
        self.source = source
        self.store = LabelStore(labels_path(paths, source))
        if order == "cars":
            from alpr.plates.prefill import car_first_order

            self.items: list[Item] = car_first_order(
                list_items(paths, source, order="name"), self.store, known_plates(paths, source)
            )
        else:
            self.items = list_items(paths, source, order=order)
        if not self.items:
            raise LabelError(f"{source!r} has nothing to label")
        self._lock = threading.Lock()
        self._images = _LRU(3)
        self._crops = _LRU(48)

    # -- images ------------------------------------------------------------- #

    def _image(self, i: int, rotation: int = 0) -> np.ndarray:
        key = (i, rotation)
        with self._lock:
            if key in self._images:
                self._images.move_to_end(key)
                return self._images[key]
        img = load_image(self.items[i].image, rotation)
        with self._lock:
            return self._images.remember(key, img)

    def _box(self, i: int, rotation: int, size: tuple[int, int]) -> tuple[float, ...] | None:
        """The source's box in the rotated frame, as x1, y1, x2, y2 (rotated + padded)."""
        box = self.items[i].box
        if box is None:
            return None
        # `size` is the rotated image's; the box was drawn on the unrotated one.
        orig = (size[1], size[0]) if rotation in (90, 270) else size
        pts = rotate_points(
            [(box.x1, box.y1), (box.x2, box.y1), (box.x2, box.y2), (box.x1, box.y2)],
            rotation,
            orig,
        )
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        bw, bh = max(xs) - min(xs), max(ys) - min(ys)
        return (
            min(xs) - bw * PAD_X,
            min(ys) - bh * PAD_Y,
            max(xs) + bw * PAD_X,
            max(ys) + bh * PAD_Y,
        )

    def crop(self, i: int, rotation: int = 0) -> tuple[bytes, dict[str, float]]:
        """The display JPEG for item `i` turned `rotation` degrees clockwise, and how
        display pixels map to that (rotated) image."""
        key = (i, rotation)
        with self._lock:
            if key in self._crops:
                return self._crops[key]
        img = self._image(i, rotation)
        h, w = img.shape[:2]
        padded = self._box(i, rotation, (w, h))
        if padded is None:
            x0, y0, x1, y1 = 0, 0, w, h
        else:
            x0, y0 = max(0, int(padded[0])), max(0, int(padded[1]))
            x1, y1 = min(w, int(padded[2])), min(h, int(padded[3]))
        region = img[y0:y1, x0:x1]
        cw, ch = x1 - x0, y1 - y0
        scale = min(DISPLAY_MAX / max(cw, ch), MAX_UPSCALE)
        scale = max(scale, min(DISPLAY_MIN_W / cw, MAX_UPSCALE))
        dw, dh = max(1, round(cw * scale)), max(1, round(ch * scale))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        shown = cv2.resize(region, (dw, dh), interpolation=interp)
        ok, buf = cv2.imencode(
            ".jpg", cv2.cvtColor(shown, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92]
        )
        if not ok:
            raise RectifyError(f"could not encode crop for {self.items[i].key}")
        meta = {
            "ox": float(x0),
            "oy": float(y0),
            "scale": float(dw / cw),
            "width": dw,
            "height": dh,
            "image_w": w,
            "image_h": h,
            "rotation": rotation,
        }
        with self._lock:
            return self._crops.remember(key, (buf.tobytes(), meta))

    def to_image_coords(
        self, i: int, points: Sequence[Sequence[float]], rotation: int = 0
    ) -> list[tuple[float, float]]:
        _, m = self.crop(i, rotation)
        return [(m["ox"] + x / m["scale"], m["oy"] + y / m["scale"]) for x, y in points]

    def to_display_coords(
        self, i: int, points: Sequence[Sequence[float]], rotation: int = 0
    ) -> list[list[float]]:
        _, m = self.crop(i, rotation)
        return [[(x - m["ox"]) * m["scale"], (y - m["oy"]) * m["scale"]] for x, y in points]

    def reframe(
        self, i: int, points: Sequence[Sequence[float]], src: int, dst: int
    ) -> list[tuple[float, float]]:
        """Image-frame points under rotation `src`, re-expressed under rotation `dst`."""
        if src == dst:
            return [(float(x), float(y)) for x, y in points]
        _, m = self.crop(i, src)
        w, h = int(m["image_w"]), int(m["image_h"])
        orig = (h, w) if src in (90, 270) else (w, h)
        return rotate_points(unrotate_points(points, src, orig), dst, orig)

    def preview(
        self, i: int, display_points: Sequence[Sequence[float]], rotation: int = 0
    ) -> bytes:
        """Rectified crop at PREVIEW_SCALE, with the MT-001 cells drawn over it."""
        corners = self.to_image_coords(i, display_points, rotation)
        flat = rectify(self._image(i, rotation), corners, CANONICAL_SIZE)
        return encode_jpeg(overlay_geometry(flat, PREVIEW_SCALE))

    # -- labels ------------------------------------------------------------- #

    def view(self, i: int, rotation: int | None = None) -> dict[str, Any]:
        """Item `i` as the page shows it. With `rotation` None, the saved label's
        rotation (or 0); a saved label's corners are re-expressed for the rotation
        actually shown, so turning a labelled photo keeps its corners on the plate."""
        item = self.items[i]
        label = self.store.get(item.key)
        saved_rot = rotation_of(label.tags) if label is not None else 0
        rot = saved_rot if rotation is None else _rotation(rotation)
        _, meta = self.crop(i, rot)
        out: dict[str, Any] = {
            "index": i,
            "total": len(self.items),
            "key": item.key,
            "crop": meta,
            "rotation": rot,
            "label": None,
        }
        if label is not None:
            points = []
            if label.corners:
                pts = self.reframe(i, label.corners, saved_rot, rot)
                points = self.to_display_coords(i, pts, rot)
            out["label"] = {
                "plate": label.plate or "",
                "plate_type": label.plate_type.value,
                "tags": [t for t in without_rotation(label.tags) if t not in AUTO_TAGS],
                "points": points,
            }
            if AUTO_TAG in label.tags:
                extra = (item.record.extra or {}) if item.record else {}
                out["auto"] = {
                    "read": extra.get("autoread"),
                    "check": extra.get("check", []) if AUTO_CHECK_TAG in label.tags else [],
                    "text_ok": AUTO_TEXT_OK_TAG in label.tags,
                }
        return out

    def save(self, i: int, payload: dict[str, Any]) -> dict[str, Any]:
        points = payload.get("points") or []
        rot = _rotation(payload.get("rotation") or 0)
        try:
            plate_type = PlateType(payload.get("plate_type") or "particular")
        except ValueError:
            raise LabelError(f"unknown plate type {payload.get('plate_type')!r}") from None
        corners = self.to_image_coords(i, points, rot) if points else None
        if corners is not None and len(corners) != 4:
            raise LabelError(f"click exactly four corners (got {len(corners)})")
        # Saving is verifying: a pre-filled label stops being `auto` here.
        tags = [t for t in (payload.get("tags") or []) if t not in AUTO_TAGS]
        key = self.items[i].key
        self.store.put(
            key,
            plate=payload.get("plate"),
            plate_type=plate_type,
            corners=corners,
            tags=with_rotation(tags, rot),
        )
        if self.items[i].record is not None and "autoread" in (self.items[i].record.extra or {}):
            from alpr.plates.prefill import propagate_text

            propagate_text(self.store, self.items, key)
        return self.state()

    def delete(self, i: int) -> dict[str, Any]:
        self.store.delete(self.items[i].key)
        return self.state()

    def state(self) -> dict[str, Any]:
        labels = [self.store.get(it.key) for it in self.items]
        done = [lb is not None and is_verified(lb) for lb in labels]
        cov = coverage(self.store.all())
        first_open = next((i for i, d in enumerate(done) if not d), 0)
        plates = sorted({lb.plate for lb in self.store.all() if lb.plate and is_verified(lb)})
        return {
            "source": self.source,
            "total": len(self.items),
            "labelled": sum(done),
            "prefilled": sum(lb is not None and not d for lb, d in zip(labels, done, strict=True)),
            "done": done,
            "first_open": first_open,
            "tags": list(KNOWN_TAGS),
            "types": [t.value for t in PlateType],
            "plates": plates,
            "coverage": {
                "distinct_plates": cov.distinct_plates,
                "by_type": cov.by_type,
                "char_counts": cov.char_counts,
                "missing": cov.missing(),
            },
        }


def _rotation(value: Any) -> int:
    try:
        deg = int(value)
    except (TypeError, ValueError):
        raise LabelError(f"rotation must be one of {ROTATIONS}, got {value!r}") from None
    if deg not in ROTATIONS:
        raise LabelError(f"rotation must be one of {ROTATIONS}, got {value!r}")
    return deg


def encode_jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise RectifyError("JPEG encoding failed")
    return buf.tobytes()


def overlay_geometry(flat: np.ndarray, scale: int, geometry: PlateGeometry = MT001) -> np.ndarray:
    """Upscale a rectified crop (nearest-neighbour: show the pixels the model sees)
    and outline where MT-001 says the characters and municipality band are."""
    h, w = flat.shape[:2]
    big = cv2.resize(flat, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    canvas = (w * scale, h * scale)
    layer = big.copy()
    rects = [*geometry.char_boxes(), geometry.muni_band]
    for k, rect in enumerate(rects):
        r = geometry.to_px(rect, canvas)
        color = (0, 200, 255) if k < 6 else (255, 80, 200)
        cv2.rectangle(layer, (round(r.x), round(r.y)), (round(r.right), round(r.bottom)), color, 1)
    return cv2.addWeighted(layer, 0.75, big, 0.25, 0)


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #


def _ui_html() -> bytes:
    return resources.files("alpr.plates").joinpath("annotate_ui.html").read_bytes()


def make_handler(app: AnnotateApp) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "annotate"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet by default
            pass

        # -- helpers -------------------------------------------------------- #

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            self._send(status, json.dumps(obj).encode(), "application/json")

        def _error(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
            self._json({"error": message}, status)

        def _index(self, part: str) -> int | None:
            stem = part.split(".")[0]
            if not stem.isdigit():
                return None
            i = int(stem)
            return i if 0 <= i < len(app.items) else None

        # -- routes --------------------------------------------------------- #

        def do_GET(self) -> None:  # noqa: N802 — http.server API
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            query = parse_qs(url.query)
            try:
                raw_rot = (query.get("r") or [None])[0]
                rot = None if raw_rot is None else _rotation(raw_rot)
                if not parts:
                    self._send(HTTPStatus.OK, _ui_html(), "text/html; charset=utf-8")
                elif parts == ["api", "state"]:
                    self._json(app.state())
                elif len(parts) == 3 and parts[:2] == ["api", "item"]:
                    i = self._index(parts[2])
                    if i is None:
                        return self._error("no such item", 404)
                    self._json(app.view(i, rot))
                elif len(parts) == 3 and parts[:2] == ["api", "crop"]:
                    i = self._index(parts[2])
                    if i is None:
                        return self._error("no such item", 404)
                    body, _ = app.crop(i, rot or 0)
                    self._send(HTTPStatus.OK, body, "image/jpeg")
                elif len(parts) == 3 and parts[:2] == ["api", "preview"]:
                    i = self._index(parts[2])
                    if i is None:
                        return self._error("no such item", 404)
                    raw = (query.get("p") or [""])[0]
                    nums = [float(v) for v in raw.split(",") if v]
                    if len(nums) != 8:
                        return self._error("need four corners")
                    pts = [(nums[k], nums[k + 1]) for k in range(0, 8, 2)]
                    self._send(HTTPStatus.OK, app.preview(i, pts, rot or 0), "image/jpeg")
                else:
                    self._error("not found", 404)
            except (LabelError, RectifyError, ValueError) as exc:
                self._error(str(exc))

        def do_POST(self) -> None:  # noqa: N802 — http.server API
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self._error("body is not JSON")
            if len(parts) != 3 or parts[0] != "api" or parts[1] not in ("label", "delete"):
                return self._error("not found", 404)
            i = self._index(parts[2])
            if i is None:
                return self._error("no such item", 404)
            try:
                result = app.save(i, payload) if parts[1] == "label" else app.delete(i)
                self._json(result)
            except (LabelError, RectifyError, ValueError) as exc:
                self._error(str(exc))

    return Handler


def make_server(app: AnnotateApp, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """Bound to loopback only: labels and photos never leave this machine."""
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))


# --------------------------------------------------------------------------- #
# Contact sheet and layout measurement
# --------------------------------------------------------------------------- #


def _labelled_quads(app_paths: DataPaths, source: str) -> list[tuple[Item, Any]]:
    store = LabelStore(labels_path(app_paths, source))
    out = []
    for item in list_items(app_paths, source, order="name"):
        lb = store.get(item.key)
        if lb is not None and lb.corners is not None and is_verified(lb):
            out.append((item, lb))
    return out


def contact_sheet(
    paths: DataPaths, source: str, *, n: int = 12, cols: int = 4, seed: int = 0
) -> np.ndarray:
    """Rectified crops of `n` labelled plates, captioned. The Sprint 2.1 eyeball check:
    every plate flat, upright, filling the frame. Any rotated or mirrored crop means
    a corner-order bug — fix it here, not in Phase 4."""
    pairs = _labelled_quads(paths, source)
    if not pairs:
        raise LabelError(f"no labelled plates with corners for {source!r} yet")
    rng = np.random.default_rng(seed)
    if len(pairs) > n:
        pairs = [pairs[k] for k in sorted(rng.choice(len(pairs), n, replace=False))]
    scale = 2
    tile_w, tile_h = CANONICAL_SIZE[0] * scale, CANONICAL_SIZE[1] * scale
    cap = 26
    rows = -(-len(pairs) // cols)
    sheet = np.full((rows * (tile_h + cap), cols * tile_w, 3), 255, np.uint8)
    for k, (item, lb) in enumerate(pairs):
        flat = rectify(load_labelled_image(item.image, lb), lb.corners, CANONICAL_SIZE)
        tile = cv2.resize(flat, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
        r, c = divmod(k, cols)
        y, x = r * (tile_h + cap), c * tile_w
        sheet[y : y + tile_h, x : x + tile_w] = tile
        text = f"{lb.plate or '?'}  {lb.plate_type.value}"
        cv2.putText(
            sheet,
            text,
            (x + 6, y + tile_h + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    return sheet


def measure_layout(
    samples: Sequence[tuple[np.ndarray, Any]], geometry: PlateGeometry = MT001
) -> tuple[dict[str, list[float]], int]:
    """Measure character and municipality positions on rectified plates, in mm.

    Each plate is rectified at 4 px/mm, binarised, and its six character blobs found.
    Positions use blob *centres* and the shared top/bottom line, which do not depend
    on which glyph sits in a cell (a "1" is narrow, an "M" wide; their centres are
    still the cell's). Returns per-field measurement lists and how many plates were
    skipped because six clean character blobs could not be isolated.
    """
    px = 4.0
    size = geometry.render_size(px)
    out: dict[str, list[float]] = {
        k: []
        for k in (
            "char_top",
            "char_h",
            "char_gap",
            "logo_gutter",
            "muni_gap",
            "muni_h",
            "side_margin",
        )
    }
    skipped = 0
    for image, corners in samples:
        flat = rectify(image, corners, size)
        gray = cv2.cvtColor(flat, cv2.COLOR_RGB2GRAY)
        _, th = cv2.threshold(
            cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        _, _, stats, _ = cv2.connectedComponentsWithStats(th)
        chars = find_characters(gray, px)
        if chars is None:
            skipped += 1
            continue
        tops = [s[1] / px for s in chars]
        bottoms = [(s[1] + s[3]) / px for s in chars]
        centres = [(s[0] + s[2] / 2) / px for s in chars]
        top, bottom = statistics.median(tops), statistics.median(bottoms)
        pitch = ((centres[2] - centres[0]) + (centres[5] - centres[3])) / 4.0
        out["char_top"].append(top)
        out["char_h"].append(bottom - top)
        out["char_gap"].append(pitch - geometry.char_w)
        out["logo_gutter"].append((centres[3] - centres[2]) - geometry.char_w)
        out["side_margin"].append(
            (
                (centres[0] - geometry.char_w / 2)
                + (geometry.plate_w - centres[5] - geometry.char_w / 2)
            )
            / 2
        )
        x_lo, x_hi = chars[0][0], chars[5][0] + chars[5][2]
        muni = [
            s
            for s in stats[1:]
            if bottom * px < s[1] < (bottom + 30) * px
            and 10 * px < s[3] < 32 * px
            and x_lo <= s[0] <= x_hi
        ]
        if len(muni) >= 3:
            m_top = statistics.median(s[1] / px for s in muni)
            m_bot = statistics.median((s[1] + s[3]) / px for s in muni)
            out["muni_gap"].append(m_top - bottom)
            out["muni_h"].append(m_bot - m_top)
    return out, skipped


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _has_autoread(paths: DataPaths, source: str) -> bool:
    items = list_items(paths, source, order="name") if source != "own_photos" else []
    return any(it.record is not None and "autoread" in (it.record.extra or {}) for it in items)


def cmd_serve(args: argparse.Namespace) -> int:
    paths = DataPaths.default()
    order = args.order or ("cars" if _has_autoread(paths, args.source) else "size")
    app = AnnotateApp(paths, args.source, order=order)
    server = make_server(app, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    st = app.state()
    print(
        f"labelling {args.source}: {len(app.items)} items, {st['labelled']} verified, "
        f"{st['prefilled']} pre-filled to check (order: {order})"
    )
    print(f"labels file: {app.store.path}")
    print(f"open {url}   (Ctrl-C to stop; every save is written immediately)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    paths = DataPaths.default()
    items = list_items(paths, args.source)
    store = LabelStore(labels_path(paths, args.source))
    cov = coverage(store.all())
    with_corners = sum(1 for lb in store.all() if lb.corners and is_verified(lb))
    auto = [lb for lb in store.all() if not is_verified(lb)]
    print(f"{args.source}: {cov.labelled} of {len(items)} labelled ({with_corners} with corners)")
    if auto:
        text_ok = sum(AUTO_TEXT_OK_TAG in lb.tags for lb in auto)
        check = sum(AUTO_CHECK_TAG in lb.tags for lb in auto)
        print(
            f"pre-filled, not yet verified: {len(auto)} ({check} with characters to check, "
            f"{text_ok} whose car's text is already confirmed)"
        )
    if _has_autoread(paths, args.source):
        from alpr.plates.prefill import corner_agreement

        agr = corner_agreement(paths, args.source)
        if agr is not None:
            print(
                f"estimated vs corrected corners over {agr.n} verified photos: mean "
                f"{agr.mean_pct:.1f}% of plate width, p95 {agr.p95_pct:.1f}%; "
                f"auto-read text corrected on {agr.text_fixed}"
            )
    print(f"labels file: {store.path}")
    if cov.by_type:
        print("by type: " + ", ".join(f"{k} {v}" for k, v in sorted(cov.by_type.items())))
    print(f"distinct particular plates: {cov.distinct_plates}")
    missing = cov.missing()
    print("\ncharacter coverage (distinct plates; gate: every character >= 5)")
    line = "  ".join(f"{c}:{n}" for c, n in cov.char_counts.items())
    print("  " + line)
    if missing:
        print(f"\nbelow 5: {' '.join(sorted(missing))}")
    else:
        print("\nevery character appears at least 5 times")
    return 0


def cmd_prefill(args: argparse.Namespace) -> int:
    from alpr.plates.prefill import prefill

    paths = DataPaths.default()
    if not _has_autoread(paths, args.source):
        raise LabelError(f"{args.source!r} has no auto-read text in its index")
    r = prefill(paths, args.source)
    rms = statistics.median(r.rms_mm) if r.rms_mm else float("nan")
    print(
        f"{args.source}: pre-filled {r.written} ({r.to_check} with characters to check); "
        f"{r.kept} already labelled and untouched; {r.no_text} without readable text; "
        f"{r.bad_fit} whose character boxes did not fit a plate"
    )
    print(f"median corner-fit residual {rms:.1f} mm")
    print(f"next: annotate serve {args.source}   (pre-filled photos come in new-car-first order)")
    return 0


def cmd_splits(args: argparse.Namespace) -> int:
    from alpr.plates import splits

    paths = DataPaths.default()
    if args.check:
        problems = splits.verify(paths, args.name)
        print(f"splits {args.name}: " + ("intact, no leaks" if not problems else "PROBLEMS"))
        for p in problems:
            print("  " + p)
        return 1 if problems else 0
    if args.replace and not args.reason:
        raise LabelError("--replace needs --reason")
    r = splits.build(
        paths,
        name=args.name,
        test_name=args.test,
        replace_reason=args.reason if args.replace else None,
    )
    tiers = ", ".join(f"{k} {v}" for k, v in sorted(r.train_by_tier.items()))
    print(f"splits written to {r.path}")
    print(f"  CO-test   '{r.test_name}': {r.test_cars} particular cars (frozen, referenced)")
    types = ", ".join(f"{k} {v}" for k, v in sorted(r.train_by_type.items()))
    print(f"  CO-train  {r.train} photos, {r.train_cars} particular cars ({tiers})")
    print(f"              by plate type: {types}")
    for src, n in sorted(r.train_by_source.items()):
        print(f"              {src}: {n}")
    print(f"  CO-unlab  {r.unlab} photos (text unconfirmed, corners estimated)")
    print(
        f"  excluded  {r.excluded_test_car} photos of test cars, {r.excluded_test_photo} test "
        f"photos/copies, {r.unlab_excluded_maybe_test} unlabelled that could be test cars"
    )
    print("  audit: no car crosses CO-train / CO-unlab / CO-test")
    return 0


def cmd_sheet(args: argparse.Namespace) -> int:
    paths = DataPaths.default()
    sheet = contact_sheet(paths, args.source, n=args.n, seed=args.seed)
    out = Path(args.out) if args.out else paths.root / "labels" / f"{args.source}_sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"written to {out}")
    print("check: every plate flat, upright and filling the frame; none rotated or mirrored")
    return 0


def cmd_measure(args: argparse.Namespace) -> int:
    paths = DataPaths.default()
    pairs = [
        (item, lb)
        for item, lb in _labelled_quads(paths, args.source)
        if lb.plate_type is PlateType.PARTICULAR
        and (not args.glyph_sources_only or "glyph_source" in lb.tags)
    ]
    if not pairs:
        print("no labelled particular plates with corners yet", file=sys.stderr)
        return 1
    samples = [(load_labelled_image(item.image, lb), lb.corners) for item, lb in pairs]
    results, skipped = measure_layout(samples)
    print(
        f"measured {len(pairs) - skipped} plates ({skipped} skipped: six clean characters "
        "not isolated)\n"
    )
    print(f"{'field':12s} {'MT001':>7s} {'source':>9s} {'median':>7s} {'IQR':>13s} {'n':>4s}")
    for name, values in results.items():
        current = getattr(MT001, name)
        prov = PROVENANCE[name].value if name in PROVENANCE else "derived"
        if not values:
            print(f"{name:12s} {current:7.1f} {prov:>9s} {'-':>7s} {'-':>13s} {0:4d}")
            continue
        q1, q3 = np.percentile(values, [25, 75])
        print(
            f"{name:12s} {current:7.1f} {prov:>9s} {statistics.median(values):7.1f} "
            f"{q1:6.1f}-{q3:6.1f} {len(values):4d}"
        )
    print(
        "\nThe 'source' column says where geometry.py's value came from (spec, tape or "
        "photo).\nIn photos the characters' bottom edge reads ~5 mm low (shadow of the "
        "embossing), so\nchar_h reads high and muni_gap low; compare top edges instead."
    )
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    from alpr.plates.testset import freeze

    if args.replace and not args.reason:
        raise LabelError("--replace needs --reason (it is recorded in the new set's README)")
    report = freeze(
        DataPaths.default(),
        args.sources,
        name=args.name,
        replace_reason=args.reason if args.replace else None,
    )
    types = ", ".join(f"{k} {v}" for k, v in sorted(report.by_type.items()))
    print(f"frozen to {report.path}")
    print(f"{report.entries} entries ({types}) from {report.images} images")
    print(f"{report.cars} distinct particular cars")
    print(
        f"excluded: {report.excluded_glyph_source} photos of glyph-source cars, "
        f"{report.excluded_unknown} unreadable, {report.near_duplicates} near-duplicates"
    )
    thin = report.thin_chars()
    if thin:
        print(
            "characters on fewer than 5 test cars: " + " ".join(f"{c}:{n}" for c, n in thin.items())
        )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from alpr.plates.testset import verify

    problems = verify(DataPaths.default(), args.name)
    for p in problems:
        print(p, file=sys.stderr)
    print(f"{args.name}: {'intact' if not problems else f'{len(problems)} problem(s)'}")
    return 1 if problems else 0


def cmd_glyphs(args: argparse.Namespace) -> int:
    from alpr.plates.glyphs import extract, write

    paths = DataPaths.default()
    glyphs, logo, skipped = extract(paths, args.sources)
    out = write(paths, glyphs, logo, args.sources)
    print(f"{len(glyphs)} of 36 glyphs{' + logo' if logo else ''} written to {out}")
    if skipped:
        print(f"{skipped} glyph-source plate(s) skipped: six clean characters not isolated")
    low = sorted(c for c, g in glyphs.items() if g.confidence == "low")
    if low:
        print(f"low confidence (fewer than 3 cars): {' '.join(low)}")
    missing = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" if c not in glyphs]
    if missing:
        print(f"missing: {' '.join(missing)} — tag more plates glyph_source")
    print(f"check {out / 'qa_sheet.png'} — each glyph beside its source crops")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    from alpr.plates.render import PlateSpec, render

    img = render(PlateSpec(args.plate, args.municipality, view=(0.0, args.view_y)))
    out = Path(args.out or f"{args.plate.upper()}.png")
    cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"written to {out} ({img.shape[1]} x {img.shape[0]})")
    return 0


def cmd_overlay(args: argparse.Namespace) -> int:
    from alpr.plates.render import GATE_MM, overlay_report

    paths = DataPaths.default()
    rep = overlay_report(paths, args.sources, view=(0.0, args.view_y))
    frontal, matched = rep.errors("frontal"), rep.errors("matched")
    print(f"{rep.plates} photographed plates; renders measured the same way (mm)\n")
    print(f"{'landmark':12s} {'photos':>7s} {'frontal':>8s} {'view':>7s}")
    for k, v in rep.real.items():
        print(f"{k:12s} {v:7.1f} {frontal[k]:+8.1f} {matched[k]:+7.1f}")
    worst = max(abs(v) for v in matched.values())
    print(
        f"\nworst landmark at view {rep.view[1]:g}: {worst:.2f} mm (gate {GATE_MM:g} mm) — "
        f"{'PASS' if rep.passes() else 'FAIL'}"
    )
    print(f"render time: {rep.render_ms:.1f} ms (gate 15 ms)")
    out = Path(args.out) if args.out else paths.assets_dir / "glyphs" / "overlay.png"
    cv2.imwrite(str(out), cv2.cvtColor(rep.sheet, cv2.COLOR_RGB2BGR))
    print(f"side by side (photo | render): {out}")
    return 0 if rep.passes() else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="annotate", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="open the labelling page")
    p.add_argument(
        "source", help="own_photos, or any indexed source (e.g. roboflow_proyecto_placas)"
    )
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument(
        "--order",
        choices=["size", "name", "cars"],
        default=None,
        help="largest plates first, by file name, or new cars first "
        "(default: cars for pre-filled sources, else size)",
    )
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("prefill", help="pre-fill labels from a source's auto-read text")
    p.add_argument("source", help="a source whose index carries auto-read text")
    p.set_defaults(func=cmd_prefill)

    p = sub.add_parser("splits", help="build (or --check) the study's CO-train/unlab splits")
    p.add_argument("--name", default="v1")
    p.add_argument("--test", default="provisional", help="the frozen set used as CO-test")
    p.add_argument("--check", action="store_true", help="verify checksums and leakage")
    p.add_argument("--replace", action="store_true")
    p.add_argument("--reason")
    p.set_defaults(func=cmd_splits)

    p = sub.add_parser("status", help="labelling progress and character coverage")
    p.add_argument("source")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("sheet", help="contact sheet of rectified labelled crops")
    p.add_argument("source")
    p.add_argument("-n", type=int, default=12, help="how many plates (default 12)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="output JPEG (default data/labels/<source>_sheet.jpg)")
    p.set_defaults(func=cmd_sheet)

    p = sub.add_parser("measure", help="measure plate layout from labelled plates")
    p.add_argument("source")
    p.add_argument(
        "--glyph-sources-only",
        action="store_true",
        help="only plates tagged glyph_source (sharpest, most frontal)",
    )
    p.set_defaults(func=cmd_measure)

    p = sub.add_parser("freeze", help="freeze the provisional test set")
    p.add_argument("sources", nargs="+", help="labelled sources to draw from")
    p.add_argument("--name", default="provisional", help="set name (default provisional)")
    p.add_argument(
        "--replace", action="store_true", help="replace an existing set (kept aside, not deleted)"
    )
    p.add_argument("--reason", help="why the set is replaced (required with --replace)")
    p.set_defaults(func=cmd_freeze)

    p = sub.add_parser("glyphs", help="extract the 36 characters from glyph_source plates")
    p.add_argument("sources", nargs="+", help="labelled sources to draw from")
    p.set_defaults(func=cmd_glyphs)

    p = sub.add_parser("render", help="draw a clean embossed plate")
    p.add_argument("plate", help="six characters, e.g. ABC123")
    p.add_argument("--municipality", default="BOGOTA D.C.")
    p.add_argument("--view-y", type=float, default=0.0, help="viewing tilt (0 = frontal)")
    p.add_argument("--out", help="output PNG (default <PLATE>.png)")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("overlay", help="rendered vs photographed landmarks (Sprint 2.2 gate)")
    p.add_argument("sources", nargs="+")
    p.add_argument(
        "--view-y", type=float, default=3.0, help="viewing tilt matching the photos (default 3)"
    )
    p.add_argument("--out", help="side-by-side PNG (default data/assets/glyphs/overlay.png)")
    p.set_defaults(func=cmd_overlay)

    p = sub.add_parser("verify", help="recheck a frozen test set")
    p.add_argument("--name", default="provisional")
    p.set_defaults(func=cmd_verify)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (LabelError, RectifyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
