"""Patient separation, waveform comparisons, uncertainty and paired archive checks."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.mve_train import protocol
from scripts.mve_review import audit
from scripts.mve_report import report
from scripts.mve_sensitivity import leave_one_out, OPTIONS
from scripts.verify_assets import digest
from src.mve import VIEWS, decide, design, fit_branch, predict, strata, thresholds
from src.mve_consensus import consensus
from src.mve_views import candidates, compare, views


def test_local_coupling_and_retained_candidates():
    p = np.cumsum([300] * 30 + [170, 150] + [300] * 30)
    keep = np.ones(len(p), bool)
    prior = np.zeros(len(p), int)
    prior[[5, 30, 31]] = 2
    old = np.array([5])
    assert candidates(p, keep, prior, old).tolist() == [5, 30, 31]
    keep[30] = False
    assert 30 not in candidates(p, keep, prior, old)
    with pytest.raises(ValueError):
        candidates(p[::-1], keep, prior, old)


def test_self_exclusion_and_leaf_replay():
    h = compare(np.eye(4), np.array([2, 0, 1, 1]), np.array([0]))
    assert h[0, 4] == 2 and h[0, 8] == 0
    assert views(None, None, None, None, None, np.array([], int), None).shape == (0, 65)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(120, 65))
    model = fit_branch(x, (x[:, 0] > 0).astype(int), np.arange(120) // 10, VIEWS["pre"], 7)
    before = predict(x, model)
    x[:, 25:60] += 10
    np.testing.assert_array_equal(before, predict(x, model))
    assert np.ptp(before) > 1
    assert predict(x[:0], model).shape == (0,)


def test_disagreement_veto_and_no_negative_examples():
    z = np.array([[2.0] * 5, [-6, 2, 2, 2, 6]])
    p = np.array([0.5, -1])
    a, sd = design(z, p)
    assert a[1, 2] == 0 and sd[0] < 1e-8 and sd[1] > 0.2
    cells = strata(np.array(["svdb-a", "svdb-a"]), p)
    assert cells.tolist() == [2, 3]
    q = np.array([0.91, 0.91])
    data = dict(prior=np.array([2, 2, 0]), idx=np.arange(2), keep=np.ones(3, bool))
    assert decide(data, q, sd, cells, np.full(4, 0.8))[0].tolist() == [1, 2, 0]
    assert thresholds(q, sd, cells, np.array([0, 1]))[3] == 1
    assert data["prior"].tolist() == [2, 2, 0]
    with pytest.raises(ValueError):
        design(z, np.array([1.5, -1]))


def test_svdb_only_rules_and_sensitivity():
    x = np.zeros((3, 65))
    x[:, 0] = 0.6
    x[:, 1] = [0.7, 1.4, 1.1]
    x[:, [36, 58]] = 0.9
    mean = np.full(3, 0.4)
    sd = np.full(3, 0.2)
    assert consensus(x, mean, sd, True).tolist() == [2, 3, 0]
    assert not consensus(x, mean, sd, False).any()
    assert not consensus(x, mean, sd, True, 0.05).any()


def test_no_patient_overlap():
    split = protocol()
    assert split == read("mve-frozen")["protocol"]
    people = sum((split[key] for key in ("fit", "calibration", "held", "target")), [])
    assert len(people) == len(set(people)) == 401
    assert split["target"] == ["svdb-852"]
    for key in ("fit", "calibration"):
        with pytest.raises(ValueError, match="Patient used"):
            list(audit(None, None, split[key][0]))


def test_score_selection_omits_the_evaluated_patient():
    y = np.array([1, 0, 0, 1, 1, 0])
    u = np.repeat(["a", "b", "c"], 2)
    scores = np.random.default_rng(42).random((6, len(OPTIONS)))
    q, _ = leave_one_out(y, u, scores)
    other, _ = leave_one_out(np.where(u == "a", 1 - y, y), u, scores)
    np.testing.assert_array_equal(q[u == "a"], other[u == "a"])
    result = read("mve-sensitivity")
    for path, sha in result["sources"].items():
        assert digest(Path(path)) == sha
    risk = result["brier_by_patient"]
    for name, choice in result["choices"].items():
        others = [v for k, v in risk.items() if k != name]
        assert OPTIONS[np.mean(others, axis=0).argmin()] == choice
    assert len(result["choices"]) == 11 and max(result["mean_delta_after_removal"]) < 0


def test_reproduce_all_windows_and_held_metrics():
    saved = read("mve-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = report(read("mve-records"))
    assert json.loads(json.dumps(groups, default=lambda v: v.tolist())) == saved["groups"]
    for cohort in groups.values():
        for row in cohort.values():
            new = row["full"]
            assert new["wrong"] == new["lost_v"] == new["window_regressions"] == new["regressions"] == 0
            assert row["before"]["V"]["recall"] == new["V"]["recall"]
            for key in ("N", "F"):
                assert row["before"][key] == new[key]
    target = groups["target"]["36"]
    assert (target["original_s"], target["candidate_s"]) == (42, 49)
    assert target["locked"]["correct"] == 0
    assert target["full"]["s_as_v"] == 46
    assert target["fixed_grid"]["correct"] == 2
    held = groups["held"]["36"]
    assert held["full"]["helped"] == 3 and held["full"]["correct"] == 9
    assert held["with_candidate_s"] > held["with_original_s"]
    same = saved["reliability"]["svdb"]["matched"]
    assert same["candidates"] == groups["svdb"]["36"]["original"]
    for metric in ("nll", "brier", "ece"):
        assert same["scores"]["revised"][metric] < same["scores"]["previous"][metric]
