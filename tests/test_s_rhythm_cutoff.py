"""Patient isolation, conservative calibration, budget and cohort checks."""

import csv
import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts import s_rhythm_cutoff as study
from src import s_rhythm_cutoff as rhythm


def test_recording_medians_ignore_missing_and_do_not_mix_patients():
    owner = np.array(list("aabacb"))
    x = np.array([0.03, 0, 0.07, 0.05, 0.12, 0.09])
    scale = rhythm.recording_scale(owner, x)
    np.testing.assert_allclose(scale, [0.04, 0, 0.08, 0.04, 0.12, 0.08])
    use = x > 0
    edges = rhythm.boundaries(owner[use], scale[use])
    np.testing.assert_allclose(edges, np.quantile([0.04, 0.08, 0.12], [1 / 3, 2 / 3]))
    with pytest.raises(ValueError):
        rhythm.boundaries(owner[use], x[use])
    with pytest.raises(ValueError):
        rhythm.recording_scale(owner, -x)


def test_ties_and_missing_windows_never_trigger_spurious_flags():
    b = rhythm.bands(np.array([0, 0.03, 0.04, 0.05, 0.06]), np.array([0.03, 0.05]))
    np.testing.assert_array_equal(b, [-1, 0, 1, 1, 2])
    scores = np.array([-99.0, -2.0, -3.0, -4.0, -5.0])
    m = rhythm.margin(scores, b, [-2.0, None, -4.0])
    np.testing.assert_array_equal(m, [np.inf, 0, np.inf, np.inf, -1])
    with pytest.raises(ValueError):
        rhythm.bands(np.array([0.04]), np.array([0.05, 0.03]))
    with pytest.raises(ValueError):
        rhythm.margin(scores, b, [1, np.nan, 2])


def test_calibration_budget_uses_both_tolerances_and_protects_ties():
    refs = np.full((201, 2), "S")
    refs[:2, 0] = "N"
    scores = np.arange(len(refs), dtype=float)
    scores[2] = 1
    assert rhythm.conservative_limit(scores, refs) == 1
    assert rhythm.conservative_limit(scores, refs[:, ::-1]) == 1
    assert (scores < rhythm.conservative_limit(scores, refs)).sum() == 1
    assert rhythm.conservative_limit(scores[:199], refs[:199]) == 0
    refs[:, 1] = "Q"
    assert rhythm.conservative_limit(scores, refs) is None


def test_sparse_band_abstains_and_global_ceiling_applies():
    owners = np.array(list("abcdefghijklmno"))
    band = np.repeat([0, 1, 2], 5)
    scores = np.arange(15, dtype=float)
    refs = np.full((15, 2), "S")
    refs[9, 1] = "Q"
    assert rhythm.calibrate(scores, refs, owners, band, 7.0) == [0.0, None, 7.0]
    owners[4] = "a"
    assert rhythm.calibrate(scores, refs, owners, band, 7.0) == [None, None, 7.0]


def test_retention_reports_individual_failures_even_when_pooled_passes():
    result = study.retention(
        [dict(tp=199, adaptive_tp=0), dict(tp=1, adaptive_tp=1), dict(tp=0, adaptive_tp=0)]
    )
    assert result["retained"] == 0.995 and result["within_target"]
    assert result["patients_below_target"] == 1 and result["patients_with_tp"] == 2
    with pytest.raises(ValueError):
        study.retention([dict(tp=0, adaptive_tp=0)])


def test_held_references_never_enter_model_or_calibration(monkeypatch):
    # A model with predictable scores makes changes to held labels easy to detect.
    dev = [f"p{i}" for i in range(30)]
    held = ["h"]
    owner = np.array(dev + held)
    x = np.ones((len(owner), len(study.base.FIELDS)))
    x[-1, 0] = 0.5
    scale = np.full(len(x), 0.03)
    refs = np.full((len(x), 2), "S")

    class Model:
        def decision_function(self, z):
            return z[:, 0]

    def fit(z, labels, people):
        assert "h" not in people and len(people) == 18
        return Model()

    monkeypatch.setattr(study.base, "fit", fit)
    before, details = study.evaluate("rr", dev, held, owner, refs, x, scale)
    refs[-1] = "N"
    after, _ = study.evaluate("rr", dev, held, owner, refs, x, scale)
    assert before["adaptive"][-1]
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])
    assert all(f["bands"][0]["100"]["patients"] == 6 for f in details)


def test_rebuild_ledger_and_compare_each_fold(tmp_path, monkeypatch):
    original = study.LEDGER
    expected = json.loads(study.OUTPUT.read_text())
    monkeypatch.setattr(study, "LEDGER", tmp_path / "replay.csv")
    monkeypatch.setattr(study, "OUTPUT", tmp_path / "replay.json")
    with threadpool_limits(1):
        study.run()
    actual = json.loads(study.OUTPUT.read_text())
    actual["sources"][original.as_posix()] = actual["sources"].pop(study.LEDGER.as_posix())
    assert actual == expected
    assert study.LEDGER.read_text() == original.read_text()
    with original.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len({(r["model"], r["patient"], r["ms"]) for r in rows}) == len(rows) == 2 * 691 * 2
    for model in study.MODELS:
        for ms in study.base.TOLERANCES:
            for fold in ("0", "1", "2", "3", "4", "held"):
                subset = [r for r in rows if (r["model"], r["ms"], r["fold"]) == (model, ms, fold)]
                assert len(subset) == (41 if fold == "held" else 130)
                totals = [
                    sum(int(r[p + "_" + suffix]) for suffix in ("fp", "tp", "unscored") for r in subset)
                    for p in ("adaptive", "equal_fixed")
                ]
                assert totals[0] == totals[1]
