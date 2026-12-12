"""Pre-filled labels: corner estimates, car groups, the queue, and verification in the app."""

from __future__ import annotations

import numpy as np
import pytest

from alpr.data_sources.base import PlateType
from alpr.plates.annotate import AnnotateApp
from alpr.plates.labels import (
    AUTO_TAG,
    AUTO_TEXT_OK_TAG,
    LabelError,
    LabelStore,
    coverage,
    is_verified,
    labels_path,
    list_items,
)
from alpr.plates.prefill import (
    car_first_order,
    car_groups,
    corner_agreement,
    estimate_corners,
    prefill,
    propagate_text,
)
from alpr.plates.testset import load_entries

from .study_fixtures import QUAD, build_study, char_boxes_for, label_pc, true_corners


@pytest.mark.parametrize(
    ("theta", "sx", "sy"), [(0.0, 1.0, 1.0), (10.0, 0.8, 1.4), (-14.0, 1.2, 2.0), (5.0, 0.6, 1.0)]
)
def test_corners_are_recovered_under_rotation_and_stretch(theta, sx, sy):
    """The images were stretched to 416 x 416 then rotated: an anisotropic scale
    followed by an in-plane turn. The estimate must undo both."""
    est = estimate_corners(char_boxes_for(theta, sx, sy))
    want = true_corners(theta, sx, sy)
    plate_w_px = np.linalg.norm(want[1] - want[0])
    err = np.linalg.norm(np.array(est.corners) - want, axis=1).max()
    assert err < 0.01 * plate_w_px
    assert est.rms_mm < 0.5
    assert est.angle_deg == pytest.approx(theta, abs=0.5)


def test_a_misplaced_box_shows_in_the_residual():
    boxes = char_boxes_for()
    b = boxes[2]
    boxes[2] = type(b)(b.x1, b.y1 + 40, b.x2, b.y2 + 40)
    assert estimate_corners(boxes).rms_mm > 6.0


def test_corner_estimate_needs_six_boxes():
    with pytest.raises(LabelError):
        estimate_corners(char_boxes_for()[:5])


def test_patterns_with_unknowns_join_the_one_clean_reading_they_match(tmp_path):
    paths = build_study(tmp_path)
    groups = car_groups(list_items(paths, "pc", order="name"))
    assert groups["raw/pc/p1.png"] == groups["raw/pc/p2.png"] == "NEW333"
    assert groups["raw/pc/p3.png"] == "TST111"  # TST11? matches only TST111
    assert "raw/pc/p6.png" not in groups  # no reading, no group


def test_prefill_writes_auto_labels_only_where_there_is_text(tmp_path):
    paths = build_study(tmp_path)
    r = prefill(paths, "pc")
    assert (r.written, r.to_check, r.no_text) == (5, 1, 1)
    store = LabelStore(labels_path(paths, "pc"))
    p3 = store.get("raw/pc/p3.png")
    assert AUTO_TAG in p3.tags and "auto_check" in p3.tags
    assert p3.plate == "TST110"  # the ? filled with its likeliest character
    assert all(not is_verified(lb) for lb in store.all())
    assert coverage(store.all()).labelled == 0  # pre-fills are not labels
    assert prefill(paths, "pc").kept == 5  # a second run touches nothing


def test_the_queue_puts_one_photo_of_each_new_car_first(tmp_path):
    paths = build_study(tmp_path)
    prefill(paths, "pc")
    store = LabelStore(labels_path(paths, "pc"))
    items = list_items(paths, "pc", order="name")
    order = [it.key.split("/")[-1] for it in car_first_order(items, store, known={"TST111"})]
    # new cars' first photos, then their other photos, then cars known elsewhere,
    # then the unreadable
    assert order[:2] == ["p1.png", "p4.png"]
    assert order[2] == "p2.png"
    assert set(order[3:5]) == {"p3.png", "p5.png"}
    assert order[-1] == "p6.png"


def test_saving_in_the_app_verifies_and_passes_the_text_to_the_cars_copies(tmp_path):
    paths = build_study(tmp_path)
    prefill(paths, "pc")
    app = AnnotateApp(paths, "pc", order="cars")
    i = next(k for k, it in enumerate(app.items) if it.key == "raw/pc/p1.png")
    view = app.view(i)
    assert view["auto"]["read"] == "NEW333"
    assert AUTO_TAG not in view["label"]["tags"]  # the page never sees the auto tags
    before = app.state()["labelled"]
    app.save(
        i,
        {
            "points": app.to_display_coords(i, QUAD),
            "plate": "NEW333",
            "plate_type": "particular",
            "tags": [AUTO_TAG],  # as the page would send back what it loaded
        },
    )
    p1, p2 = app.store.get("raw/pc/p1.png"), app.store.get("raw/pc/p2.png")
    assert is_verified(p1)
    assert not is_verified(p2) and AUTO_TEXT_OK_TAG in p2.tags and p2.plate == "NEW333"
    assert app.state()["labelled"] == before + 1


def test_a_corrected_reading_propagates_the_correction(tmp_path):
    paths = build_study(tmp_path)
    prefill(paths, "pc")
    store = LabelStore(labels_path(paths, "pc"))
    store.put("raw/pc/p1.png", plate="NEW338", plate_type=PlateType.PARTICULAR, corners=QUAD)
    n = propagate_text(store, list_items(paths, "pc", order="name"), "raw/pc/p1.png")
    assert n == 1 and store.get("raw/pc/p2.png").plate == "NEW338"


def test_corner_agreement_compares_estimates_with_corrections(tmp_path):
    paths = build_study(tmp_path)
    assert corner_agreement(paths, "pc") is None
    label_pc(paths)
    agr = corner_agreement(paths, "pc")
    assert agr.n == 2  # p1 and p5 are verified
    assert agr.mean_pct > 0


def test_freezing_never_reads_a_pre_fill(tmp_path):
    from alpr.plates.testset import freeze

    paths = build_study(tmp_path)
    prefill(paths, "pc")
    freeze(paths, ["pc"], name="trial")
    assert load_entries(paths, "trial") == []  # nothing verified yet
