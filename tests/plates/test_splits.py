"""The study splits: what goes where, and that no car crosses into CO-test."""

from __future__ import annotations

import json
import os
import shutil
import stat

import pytest

from alpr.plates.annotate import main
from alpr.plates.splits import (
    TRAIN_NAME,
    SplitEntry,
    SplitError,
    audit,
    build,
    collect,
    load,
    splits_dir,
    verify,
)
from alpr.plates.testset import frozen_dir

from .study_fixtures import build_study, label_pc


@pytest.fixture
def study(tmp_path):
    paths = build_study(tmp_path)
    label_pc(paths)
    return paths


def _by(entries, split):
    return {e.key.split("/")[-1]: e for e in entries if e.split == split}


def test_train_holds_verified_and_text_verified_cars_but_no_test_car(study):
    entries, report = collect(study)
    train = _by(entries, "train")
    assert set(train) == {"g1.png", "p1.png", "p2.png"}
    assert train["p1.png"].tier == "verified"
    assert train["p2.png"].tier == "text_verified"
    assert train["p2.png"].grayscale and not train["g1.png"].grayscale
    # t1, t2 are CO-test photos; p5 is the CO-test car photographed again
    assert report.excluded_test_car == 3


def test_unlab_admits_only_readings_that_cannot_be_a_test_car(study):
    entries, report = collect(study)
    unlab = _by(entries, "unlab")
    assert set(unlab) == {"p4.png"}  # p3 reads TST11?, which could be TST111
    assert unlab["p4.png"].plate is None and unlab["p4.png"].tier == "estimated"
    assert report.unlab_excluded_maybe_test == 1
    assert report.unlab_excluded_no_read == 1  # p6


def test_a_re_uploaded_test_photo_is_caught_by_its_hash(study):
    """Same photo, different file and a different (wrong) plate string."""
    from alpr.data_sources.base import PlateType
    from alpr.plates.labels import LabelStore, labels_path

    shutil.copyfile(study.root / "raw/rf/t1.png", study.root / "raw/pc/p1.png")
    store = LabelStore(labels_path(study, "pc"))
    lb = store.get("raw/pc/p1.png")
    store.put(lb.filename, plate="NEW333", plate_type=PlateType.PARTICULAR, corners=lb.corners)
    entries, report = collect(study)
    assert "p1.png" not in _by(entries, "train")
    assert report.excluded_test_photo == 1


def test_audit_reports_every_kind_of_leak():
    def entry(split, plate=None, pattern=None, image="raw/x.png"):
        return SplitEntry(
            split, "s", image, image, plate, pattern, "particular", [], [], "g", "verified",
            False, "0",
        )  # fmt: skip

    problems = audit(
        [
            entry("train", plate="TST111", image="raw/a.png"),
            entry("unlab", pattern="TS?111", image="raw/b.png"),
            entry("train", plate="OK0001", image="raw/test.png"),
            entry("train", plate="OK0002", image="raw/c.png"),
            entry("unlab", pattern="ZZZ999", image="raw/c.png"),
        ],
        test_plates={"TST111"},
        test_images={"raw/test.png"},
    )
    text = "\n".join(problems)
    assert "TST111 is a CO-test car" in text
    assert "TS?111 may be a CO-test car" in text
    assert "photo is in CO-test" in text
    assert "both train and unlab" in text


def test_build_writes_checksummed_splits_that_load_back(study):
    report = build(study)
    root = splits_dir(study, "v1")
    assert report.train == 3 and report.train_cars == 2 and report.unlab == 1
    meta = json.loads((root / "splits.json").read_text())
    assert meta["test"]["name"] == "provisional"
    assert len(load(study)) == 4
    assert verify(study) == []
    assert "CO-test: frozen set 'provisional'" in (root / "README.txt").read_text()


def test_build_refuses_to_overwrite_and_replaces_only_with_a_reason(study):
    build(study)
    with pytest.raises(SplitError, match="never rewritten"):
        build(study)
    build(study, replace_reason="more labels")
    assert any(p.name.startswith("v1.replaced-") for p in splits_dir(study, "v1").parent.iterdir())


def test_tampering_or_a_new_test_set_is_detected(study):
    build(study)
    root = splits_dir(study, "v1")
    with open(root / TRAIN_NAME, "a") as f:
        f.write("\n")
    assert any("changed" in p for p in verify(study))
    with pytest.raises(SplitError):
        load(study)


def test_splits_built_on_another_test_version_are_refused(study):
    build(study)
    sums = frozen_dir(study, "provisional") / "SHA256SUMS"
    os.chmod(sums, stat.S_IWUSR | stat.S_IRUSR)
    sums.write_text(sums.read_text() + "0" * 64 + "  extra\n")
    assert any("not the version" in p for p in verify(study))


def test_cli_builds_and_checks(study, monkeypatch, capsys):
    from alpr.data_sources.storage import DataPaths

    monkeypatch.setattr(DataPaths, "default", classmethod(lambda cls: study))
    assert main(["splits"]) == 0
    assert "CO-train  3 photos, 2 particular cars" in capsys.readouterr().out
    assert main(["splits", "--check"]) == 0
    assert "intact, no leaks" in capsys.readouterr().out


def test_trailer_plates_train_but_are_not_counted_as_cars(study):
    from alpr.data_sources.base import PlateType
    from alpr.plates.labels import LabelStore, labels_path

    store = LabelStore(labels_path(study, "pc"))
    lb = store.get("raw/pc/p4.png")
    store.put(lb.filename, plate="R27484", plate_type=PlateType.TRAILER, corners=lb.corners)
    entries, _ = collect(study)
    p4 = _by(entries, "train")["p4.png"]
    assert p4.plate_type == "trailer" and p4.tier == "verified"
    report = build(study)
    assert report.train == 4 and report.train_cars == 2
    assert report.train_by_type == {"particular": 3, "trailer": 1}


def test_trailer_text_is_checked():
    from alpr.data_sources.base import PlateType
    from alpr.plates.labels import LabelError, validate

    assert validate("r-27484", PlateType.TRAILER) == "R27484"
    with pytest.raises(LabelError, match="R or S and five digits"):
        validate("R2748", PlateType.TRAILER)
