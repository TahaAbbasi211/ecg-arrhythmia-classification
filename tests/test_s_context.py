"""Patient splits, workload accounting and reproducibility of the S context experiment."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts import s_context_calibrate as calibration
from scripts import s_context_crossfit as crossfit
from scripts import s_context_report as report
from scripts.verify_assets import digest
from src.s_review import FIELDS
from src.s_review_context import defer


def test_context_only_partitions_the_original_queue():
    cfg = report.config()
    rule = calibration.GRID[cfg["chosen"]]
    x = np.zeros((7, len(FIELDS)))
    x[:, 0] = 1.8
    for i, (name, key) in enumerate(
        zip(
            ("nearby", "median_coupling", "pause_mad", "median_control"),
            ("neighbors", "coupling", "spread", "distance"),
            strict=True,
        )
    ):
        j = FIELDS.index(name)
        x[:, j] = rule[key]
        x[i, j] *= 0.9 if key in ("neighbors", "spread") else 1.1
    x[4, 0] = 0
    queue = np.ones(7, bool)
    queue[5] = False
    np.testing.assert_equal(defer(x, queue, rule), np.arange(7) == 6)
    assert queue.sum() == 6
    with pytest.raises(ValueError):
        defer(x, queue.astype(int), rule)
    with pytest.raises(ValueError):
        defer(x, queue, dict(rule, spread=np.nan))
    x[6, 0] = np.inf
    with pytest.raises(ValueError):
        defer(x, queue, rule)


def test_select_enforces_both_tolerances_and_patient_coverage():
    # Removing a singleton loses one of two patients despite preserving 95% of the calls.
    refs = np.array([["N", "N"]] * 20 + [["S", "S"]] * 3 + [["Q", "N"]] * 3)
    owner = np.array(["only"] + ["many"] * 25)
    queue = np.ones(26, bool)
    masks = np.zeros((4, 26), bool)
    masks[0, [0, 20, 21, 22]] = True
    masks[1, 20:] = True  # over budget only at 150 ms
    masks[2, [1, 2, 20, 21]] = True
    masks[3, [1, 20, 21]] = True
    assert calibration.select(masks, refs, owner, queue) == 3
    with pytest.raises(ValueError, match="No feasible"):
        calibration.select(masks[:2], refs, owner, queue)


def test_frozen_calibration_rebuild(tmp_path, monkeypatch):
    cfg = report.config()
    monkeypatch.setattr(calibration, "FROZEN", tmp_path / "freeze.json")
    calibration.calibrate()
    assert json.loads(calibration.FROZEN.read_text()) == cfg
    assert len(cfg["omitted"]) == 143


def test_original_queue_is_preserved_and_reference_counts_reconcile():
    result = json.loads(report.OUTPUT.read_text())
    for name, sha in result["sources"].items():
        assert digest(Path(name)) == sha
    with report.LEDGER.open() as stream:
        events = list(csv.DictReader(stream))
    assert len(events) == len({(r["patient"], r["peak_360hz"]) for r in events}) == 74
    assert {r["sample"] for r in events} == {"calibration"}
    for ms in ("100", "150"):
        for role, rows in result["groups"].items():
            data = rows[ms]
            for metric in ("flagged", "flagged_fp", "flagged_tp", "unscored"):
                assert data["first"][metric] + data["later"][metric] == data["original"][metric]
            assert data["first"]["flagged"] == data["score_only"]["flagged"]
            if role == "calibration":
                assert data["later"]["flagged_tp"] == sum(r["ref" + ms] == "S" for r in events)
                for k in ("flagged_fp", "patients_with_flagged_fp"):
                    assert data["first"][k] >= 0.9 * data["original"][k]
            else:
                assert data["original"] == data["first"]


def test_folds_rotate_whole_patients_once():
    model, _ = calibration.inputs()
    keys = model["fit"] + model["calibration"]
    blocks = crossfit.folds(keys)
    assert blocks[0] == model["calibration"]
    assert sorted(k for group in blocks for k in group) == sorted(keys)
    for i, held in enumerate(blocks):
        cal = blocks[(i + 1) % 5]
        assert not set(cal).intersection(held)
        assert len(set(keys) - set(cal) - set(held)) == 429
    with pytest.raises(ValueError):
        crossfit.folds(["p"] * 5)


def test_rotation_matches_archive_and_equal_workload(tmp_path, monkeypatch):
    expected = json.loads(crossfit.OUTPUT.read_text())
    monkeypatch.setattr(crossfit, "OUTPUT", tmp_path / "rotations.json")
    with threadpool_limits(1):
        crossfit.run()
    actual = json.loads(crossfit.OUTPUT.read_text())
    assert actual["sources"] == expected["sources"]
    for row in actual["folds"]:
        old = expected["folds"][row["fold"]]
        assert row["rule"] == old["rule"]
        assert row["limit"] == pytest.approx(old["limit"], abs=1e-10)
        assert row["metrics"] == old["metrics"]
        for ms in ("100", "150"):
            arms = row["metrics"][ms]
            assert arms["first"]["flagged"] == arms["score_only"]["flagged"]
    assert actual["pooled"] == expected["pooled"]
    for ms in ("100", "150"):
        pooled = actual["pooled"][ms]
        assert (
            actual["deferred_false"][ms]["total"]
            == pooled["original"]["flagged_fp"] - pooled["first"]["flagged_fp"]
        )
