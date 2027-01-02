"""Patient-level S bounds, replay integrity and predicted-normal waveform controls."""

from pathlib import Path
import json

import numpy as np
import pytest

from scripts import s_target_bounds as targets
from scripts.s_review_replay import waveform_evidence
from scripts.verify_assets import digest


def test_rebuild_target_bounds(tmp_path, monkeypatch):
    expected = json.loads(targets.OUTPUT.read_text())
    for name, sha in expected["sources"].items():
        assert digest(Path(name)) == sha
    monkeypatch.setattr(targets, "OUTPUT", tmp_path / "report.json")
    targets.run()
    assert json.loads(targets.OUTPUT.read_text()) == expected
    for ms in ("100", "150"):
        result = expected["bounds"][ms]
        assert result["combined"] == dict(
            false_s=265, normal=[249, 265], ventricular=[0, 5], extra=[0, 12]
        )
        assert result["p08500"]["ventricular"] == [0, 0]
        assert result["p09882"]["normal"] == [62, 78]


def test_joint_bounds_share_one_extra_detection():
    # Three false S calls. The last must be V, so exactly one of the first two is N.
    missed = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1]])
    false = np.array([[0, 1, 0]] * 3)
    pooled = np.zeros((4, 3), int)
    pooled[:, 1] = [1, 0, 1, 1]
    system = targets.constraints(missed, false, pooled)
    assert targets.bounds(system, np.array([True, False, False]))["normal"] == [0, 1]
    assert targets.bounds(system, np.array([True, True, False])) == dict(
        normal=[1, 1], ventricular=[0, 0], extra=[1, 1]
    )
    with pytest.raises(ValueError, match="Invalid confusion"):
        targets.constraints(missed, false + 1, pooled)
    with pytest.raises(ValueError, match="Infeasible"):
        targets.bounds(targets.constraints(missed * 0, false, pooled), np.array([True, True, False]))


def test_comparison_to_same_record_normal_anchors():
    t = np.arange(40 * 250) / 250
    delta = t - np.rint(t)
    signal = np.exp(-((delta / 0.022) ** 2)) + 0.18 * np.exp(-(((delta + 0.16) / 0.026) ** 2))
    p = np.arange(1, 40) * 360
    q = np.zeros(len(p), int)
    q[15:17] = 1
    signal[(t > 16.5) & (t < 17.5)] *= -1
    data = waveform_evidence(signal, 250, p, q)
    assert (data[15, 3:] > 0.95).all()
    assert (data[16, 3:] < -0.95).all()
    assert np.isnan(waveform_evidence(signal, 250, p, np.ones_like(q))[:, 3:]).all()
    with pytest.raises(ValueError, match="outside recording"):
        waveform_evidence(signal, 250, p + 1000, q)


def test_normal_ranker_budget_rejects_missing_timing_and_invalid_scores():
    from scripts.s_normal_ranking import prioritize

    x = np.array([[1], [0], [1], [1]])
    z = np.array([3, 5, 4, 3], float)
    np.testing.assert_equal(prioritize(x, z, 2), [True, False, True, False])
    assert not prioritize(x, z, 0).any()
    with pytest.raises(ValueError):
        prioritize(x, z, 4)
    z[1] = np.nan
    with pytest.raises(ValueError):
        prioritize(x, z, 1)


def test_same_review_budget_and_regression_are_reported(tmp_path, monkeypatch):
    from scripts import s_normal_ranking
    from threadpoolctl import threadpool_limits

    saved = json.loads(s_normal_ranking.OUTPUT.read_text())
    monkeypatch.setattr(s_normal_ranking, "OUTPUT", tmp_path / "ranking.json")
    with threadpool_limits(1):
        s_normal_ranking.run()
    assert json.loads(s_normal_ranking.OUTPUT.read_text()) == saved
    for group in saved["groups"].values():
        for ms in ("100", "150"):
            assert (
                group[ms]["normal"]["flagged"] == group[ms]["original"]["flagged"] == group["reviewed"]
            )
    held = saved["groups"]["held"]["100"]
    assert held["normal"]["flagged_tp"] > held["original"]["flagged_tp"]
    assert held["normal"]["flagged_fp"] < held["original"]["flagged_fp"]
