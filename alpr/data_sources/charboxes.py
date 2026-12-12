"""Reading a plate's text from per-character boxes (Roboflow `placas-colombianas`).

That project was uploaded as a Roboflow *augmented export* — grayscale, adaptive
contrast, salt-and-pepper noise, ±15° rotation, 416 x 416, about three copies of each
photo — and its class list was overwritten by the lines of a README. The boxes are
intact: one per character, plus whole-plate and municipality boxes. The class →
character map below was recovered by eye from a sheet of sample crops per class
(Sprint 5.1). Two label schemes were merged upstream, so most digits have two ids.

Reading is a guess, never ground truth: a `CharRead` is a pre-fill for the
annotation tool, and only a human-verified label is a label.

Position settles what a box cannot: a Colombian plate is `LLLDDD`, so an O-shaped
box is `O` in positions 1–3 and `0` in positions 4–6. Any other letter/digit swap
forced by position is applied but flagged for checking, as is class 38, which mixes
`0` and `2`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from alpr.data_sources.base import Box

#: Class id → character. `?` = a class whose crops mix characters (checked by hand).
CHAR_CLASSES: dict[int, str] = {
    0: "C", 1: "9", 2: "B", 3: "?", 4: "E", 5: "F", 6: "D", 7: "A", 8: "G", 9: "0",
    10: "8", 11: "6", 12: "1", 13: "9", 14: "2", 15: "7", 16: "H", 17: "I", 18: "J",
    19: "K", 20: "L", 21: "M", 22: "N", 23: "O", 24: "P", 26: "O", 27: "R", 28: "3",
    29: "S", 30: "T", 31: "U", 32: "V", 33: "W", 34: "X", 35: "Y", 36: "Z", 38: "?",
    39: "Y", 40: "3", 41: "7", 42: "5", 43: "6", 45: "8", 46: "4", 47: "5", 48: "1",
    49: "4",
}  # fmt: skip
PLATE_CLASSES = frozenset({25, 37})
MUNICIPALITY_CLASS = 44

#: Shapes that are the same glyph family in either alphabet: no flag when position
#: picks the reading.
_O_LIKE = {"O", "0"}
_AS_LETTER = {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z", "6": "G"}
_AS_DIGIT = {"O": "0", "I": "1", "B": "8", "S": "5", "Z": "2", "G": "6"}

#: A box belongs to the main character row when it is at least this fraction of
#: the tallest character box (the municipality text is about a quarter as tall).
ROW_HEIGHT_FRACTION = 0.6

PLATE_TEXT = re.compile(r"^[A-Z]{3}[0-9]{3}$")


@dataclass(frozen=True, slots=True)
class CharRead:
    """What the boxes say. `pattern` has `?` where a character is unknown."""

    status: str  # "ok" | "check" | "unreadable"
    pattern: str | None  # e.g. "SDW22?" — None when unreadable
    check: tuple[int, ...] = ()  # 0-based positions to confirm by eye
    chars: tuple[tuple[int, Box], ...] = ()  # main-row boxes, left to right
    plate_box: Box | None = None
    reason: str = ""
    all_chars: tuple[tuple[int, Box], ...] = field(default=(), repr=False)

    @property
    def guess(self) -> str | None:
        """The pattern with each `?` filled by its likeliest character (`0`)."""
        return None if self.pattern is None else self.pattern.replace("?", "0")


def read_boxes(boxes: list[tuple[int, Box]]) -> CharRead:
    """Plate text from `(class id, box)` pairs of one image."""
    plates = [b for c, b in boxes if c in PLATE_CLASSES]
    plate_box = max(plates, key=lambda b: b.area) if plates else None
    chars = [(c, b) for c, b in boxes if c in CHAR_CLASSES]
    if len(chars) < 6:
        return CharRead("unreadable", None, plate_box=plate_box, reason=f"{len(chars)} chars")
    tallest = max(b.height for _, b in chars)
    row = sorted(
        ((c, b) for c, b in chars if b.height >= ROW_HEIGHT_FRACTION * tallest),
        key=lambda cb: cb[1].center[0],
    )
    if len(row) != 6:
        return CharRead(
            "unreadable",
            None,
            plate_box=plate_box,
            reason=f"main row has {len(row)} characters",
            all_chars=tuple(chars),
        )
    out, check = [], []
    for pos, (cls, _) in enumerate(row):
        ch = CHAR_CLASSES[cls]
        want_letter = pos < 3
        if ch == "?":
            check.append(pos)
        elif ch in _O_LIKE:
            ch = "O" if want_letter else "0"
        elif want_letter and ch.isdigit():
            ch = _AS_LETTER.get(ch, "?")
            check.append(pos)
        elif not want_letter and ch.isalpha():
            ch = _AS_DIGIT.get(ch, "?")
            check.append(pos)
        out.append(ch)
    # By construction every position is `?` or the right alphabet for its slot.
    pattern = "".join(out)
    return CharRead(
        "check" if check else "ok",
        pattern,
        tuple(check),
        tuple(row),
        plate_box,
        all_chars=tuple(chars),
    )


def matches(pattern: str, plate: str) -> bool:
    """True when `plate` is consistent with `pattern` (`?` matches any character)."""
    if len(pattern) != len(plate):
        return False
    return all(p in ("?", c) for p, c in zip(pattern, plate, strict=True))
