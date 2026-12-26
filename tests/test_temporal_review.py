"""Review timing, selective decisions and patient-specific evaluation."""

import numpy as np
import pytest
from src.shot_policy import NAMES
from src.temporal_review import evidence, verified, predict, design, select, fusion_risk, CONFIRM
from scripts.tcp_study import calibration, report, load, read
from scripts.tcp_report import check_inputs, validate_path, protected
from scripts.tcp_fetch import DATABASES


def example():
    n = 160
    x = np.zeros((n, 278), np.float32)
    x[:, 3] = 1
    x[:, [150, 214]] = 1
    z = {k: np.eye(32, dtype=np.float32)[np.zeros(n, int)] for k in NAMES}
    p = np.zeros(n, int)
    p[40:45] = 3
    p[100:120] = 2
    p[120] = 3
    scores = np.full((n, 2), 0.1)
    return x, z, p, np.ones(n, bool), scores


def test_temporal_features_ignore_future_and_current_label():
    x, z, p, v, r = example()
    data = evidence(x, z, p, v, r, 35)
    assert data["ids"][0] == 40
    assert data["proto"][0, 0, 3] == 1
    assert data["proto"][0, 2, 3] == 0
    assert data["context"][0, 4] == 0
    assert data["proto"][-1, 1, 3] == 1
    assert evidence(x, z, p, v, r, 35, static=True)["proto"][-1, 1, 3] == 0
    p[41:] = 2
    x[41:] = 77
    r[41:] = 0.96
    other = evidence(x, z, p, v, r, 35)
    for k in ("local", "context", "proto"):
        np.testing.assert_array_equal(data[k][0], other[k][0])


def test_confirmation_guard_and_cost_cap():
    x, z, p, v, r = example()
    ev = evidence(x, z, p, v, r, 35, [40])
    probability = np.tile([0.85, 0.1, 0.02], (len(ev["ids"]), 1))
    ev["verified"] = verified(x, z, v, ev["ids"], [], 35)
    rule = (0.35, 0.4, 0.9, 0.5, 0.05)
    assert not select(ev, probability, rule, 3, CONFIRM)
    ev["verified"] = verified(x, z, v, ev["ids"], [(1, 0)], 35)
    assert select(ev, probability, rule, 3, CONFIRM) == {41: 0, 42: 0, 43: 0}
    probability[1, 2] = 0.401
    assert select(ev, probability, rule, 3, CONFIRM) == {41: 0, 43: 0, 44: 0}
    with pytest.raises(ValueError):
        verified(x, z, v, ev["ids"], [(32, 0)], 35)


def test_two_leads_and_score_alignment():
    x, z, p, v, r = example()
    x[40, 214] = -1
    ev = evidence(x, z, p, v, r, 35)
    assert ev["proto"][0, 0, 2] < 0
    for mode, width in [("full", 30), ("no_context", 20), ("no_proto", 15)]:
        assert design(ev, mode).shape == (6, width)
    for value in (np.nan, -1, 1.1):
        r[0, 0] = value
        with pytest.raises(ValueError):
            evidence(x, z, p, v, r, 35)


def test_calibrated_veto_can_only_raise_f_risk():
    raw = np.array([[0.9, 0.05, 0.05], [0.02, 0.1, 0.98]])
    cal = np.array([[0.2, 0.3, 0.45], [0.4, 0.05, 0.87]])
    result = fusion_risk(raw, cal)
    np.testing.assert_array_equal(result[:, :2], raw[:, :2])
    np.testing.assert_array_equal(result[:, 2], [0.45, 0.98])
    stats = calibration(np.array([0, 3, 4]), np.vstack((raw, raw[0])))
    assert stats["n"] == 2
    assert stats["brier"] == pytest.approx((0.05**2 + 0.02**2) / 2)
    assert calibration(np.array([4]), raw[:1])["brier"] is None


def test_empty_evidence_with_frozen_model():
    x, z, p, v, r = example()
    ev = evidence(x, z, p, v, r, len(p))
    cfg = load()
    prob = predict(cfg["models"]["full"], design(ev, "full"))
    assert prob.shape == (0, 3)
    assert select(ev, prob, cfg["rule"]) == {}


def test_paired_concentration_and_regression():
    cm = np.zeros((3, 6, 7), int)
    cm[:, 0, 3] = 3
    cm[:, 2, 2] = 1
    cm[:, 3, 3] = 1
    result = report(cm, [[[1, 0, 0], [2, 0, 0]], [[1, 0, 0]], []])
    assert result["removed"] == 3 and result["benefit"] == 2 and result["outside_largest"] == 1
    changed = cm.copy()
    changed[0, 0, 3] -= 1
    changed[0, 0, 2] += 1
    assert not protected(cm, changed)
    assert report(cm, [[[0, 3, 2]], [], []])["lost_F"] == 1


def test_distinct_held_out_sources_and_fixed_first_replay():
    cohorts = check_inputs(load())
    assert sum(map(len, cohorts.values())) == 56
    for db in DATABASES:
        d = read("tcp-" + db)["full"]
        assert d["keys"] == list(cohorts[db])
        assert d["models"]["final_full"]["removed"] == 0
        assert d["models"]["final_risk"]["incorrect"] == 0
        for row in d["details"]:
            validate_path(row)


def test_match_indices_and_boundary():
    pytest.importorskip("torch")
    from scripts.tcp_data import align

    peaks = np.arange(1, 11) * 100
    sample = np.array([100, 300, 510, 550, 600, 700, 780, 995, 1100])
    labels = np.array([1, 0, 2, 1, 3, 0, 0, 1, 2])
    y, start, missed = align(peaks, sample, labels)
    assert start == 5 and y[1] == 5 and y[2] == 0 and y[5] == 3 and y[9] == 1
    np.testing.assert_array_equal(missed, [0, 1, 1, 0])
