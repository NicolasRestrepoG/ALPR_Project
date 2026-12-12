"""Reading plate text from per-character boxes (placas-colombianas)."""

from __future__ import annotations

from alpr.data_sources.base import Box
from alpr.data_sources.charboxes import CHAR_CLASSES, matches, read_boxes

#: Class ids for the characters used below (from the recovered map).
ID = {"S": 29, "D": 6, "W": 33, "2": 14, "8": 10, "0": 9, "O": 23, "B": 2, "5": 42, "?": 38}


def row(chars: str, *, x0: float = 20, h: float = 80, y: float = 50) -> list[tuple[int, Box]]:
    """Six boxes left to right, one per character, all the same height."""
    return [(ID[c], Box(x0 + 45 * k, y, x0 + 45 * k + 40, y + h)) for k, c in enumerate(chars)]


def test_a_clean_row_reads_left_to_right_whatever_the_box_order():
    boxes = row("SDW228")[::-1]
    r = read_boxes(boxes)
    assert (r.status, r.pattern, r.check) == ("ok", "SDW228", ())


def test_o_shaped_boxes_take_the_alphabet_of_their_slot_without_a_flag():
    r = read_boxes(row("OOO000"))
    assert (r.pattern, r.check) == ("OOO000", ())


def test_a_digit_in_a_letter_slot_is_swapped_and_flagged():
    r = read_boxes(row("8DW225"))  # an 8 where a letter must be
    assert r.pattern == "BDW225"
    assert r.status == "check" and r.check == (0,)


def test_the_mixed_class_is_unknown_and_flagged():
    r = read_boxes(row("SDW22?"))
    assert r.pattern == "SDW22?" and r.check == (5,)
    assert r.guess == "SDW220"


def test_municipality_and_plate_boxes_are_not_characters():
    boxes = row("SDW228") + [(44, Box(40, 140, 240, 160)), (25, Box(0, 30, 300, 170))]
    r = read_boxes(boxes)
    assert r.pattern == "SDW228"
    assert r.plate_box == Box(0, 30, 300, 170)


def test_small_boxes_below_the_row_are_ignored():
    """A stray small box (e.g. a letter of the municipality labelled as a character)."""
    boxes = row("SDW228") + [(ID["S"], Box(60, 140, 70, 160))]
    assert read_boxes(boxes).pattern == "SDW228"


def test_too_few_or_too_many_characters_is_unreadable():
    assert read_boxes(row("SDW228")[:5]).status == "unreadable"
    extra = row("SDW228") + [(ID["8"], Box(300, 50, 340, 130))]
    r = read_boxes(extra)
    assert r.status == "unreadable" and r.pattern is None and "7" in r.reason


def test_the_map_covers_every_character_of_a_plate():
    chars = set(CHAR_CLASSES.values()) - {"?"}
    assert chars >= set("ABCDEFGHIJKLMNOPRSTUVWXYZ0123456789")


def test_matches_treats_question_marks_as_wildcards():
    assert matches("SDW22?", "SDW228")
    assert matches("??W228", "SDW228")
    assert not matches("SDW22?", "SDW238")
    assert not matches("SDW22", "SDW228")
