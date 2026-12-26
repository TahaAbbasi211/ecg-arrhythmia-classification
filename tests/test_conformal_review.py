"""Calibration units, selective abstention and independent event accounting."""

import numpy as np
import pytest

from scripts.cp_report import DATABASES, frozen, patient, read, report
from src.conformal_review import fit, decide, proposals, select
from src.shot_policy import NAMES


def test_patient_maximum_and_empty_groups():
    groups = {"a": [(0.1, 0)] * 100 + [(0.2, 3)], "b": [(0.3, 5)], "c": [(0.9, 4), (None, 2)]}
    policy = fit(groups, alpha=0.4, budget=0.5)
    assert policy["patients"] == 2 and policy["rank"] == 2
    assert policy["q"] == 0.8
    assert policy["threshold"] == 0.3
    assert policy["corrected_risk"] == pytest.approx(1 / 3)
    # Too few independent patients for a 90% nontrivial quantile or 10% budget.
    conservative = fit(groups)
    assert conservative["q"] == conservative["threshold"] == 1
    assert decide(1, conservative) == ("other|F", "REVIEW")
    with pytest.raises(ValueError):
        fit({"only": [(None, 3)]})


def test_patient_weights_and_tied_risks():
    groups = {0: [(0.4, 2)] * 1000, 1: [(0.8, 2)], 2: [(0.8, 5)], 3: [(0.9, 3)]}
    assert fit(groups, budget=0.61)["threshold"] == 0.4
    assert fit(groups, budget=0.59)["threshold"] == 0.8
    rule = {"q": 0.75, "threshold": 0.875}
    assert decide(0.75, rule) == ("other|F", "REVIEW")
    assert decide(0.875, rule) == ("F", "REVIEW")
    assert decide(0.9, rule) == ("F", "F")
    assert decide(0.5, dict(rule, q=0.25)) == ("empty", "REVIEW")
    assert decide(None, rule) == ("unscored", "REVIEW")
    with pytest.raises(ValueError):
        decide(np.nan, rule)


def test_proposals_never_move_non_f_or_invalid_leads():
    p = np.array([0, 1, 2, 3, 4, 6, 3])
    n = len(p)
    x = np.zeros((n, 278), np.float32)
    z = {k: np.zeros((n, 32)) for k in NAMES}
    scores = np.full((n, 2), 0.9)
    v = np.ones(n, bool)
    v[-1] = False
    calls = proposals(x, z, p, v, scores, read("tcp-frozen")["models"]["full"])
    assert calls.keys() == {3, 6} and calls[6] is None
    assert 0 <= calls[3] <= 1


def test_cap_is_label_free_and_breaks_ties_by_position():
    calls = {i: 0.99 for i in reversed(range(20))}
    calls[19] = None
    decisions = select(calls, frozen()["primary"], "capped")
    assert [i for i, (_, a) in decisions.items() if a == "F"] == [0]


def test_referral_keeps_missed_extras_and_prior_review():
    before = np.eye(6, 7, dtype=int)
    before[4, 4] = 0
    before[5, 3] = before[3, 5] = before[2, 6] = 1
    row = dict(cm=before, calls=[[4, 0.5, 3], [8, 0.3, 5], [9, None, 4]])
    after, unit = patient(row, frozen()["primary"], "combined")
    np.testing.assert_array_equal(before[:, [0, 1, 2, 4, 5]], after[:, [0, 1, 2, 4, 5]])
    assert unit["referred"] == 3 and unit["deferred_tp"] == unit["deferred_fp"] == 1
    assert after[3, 6] == after[5, 6] == after[2, 6] == 1
    with pytest.raises(ValueError):
        patient(dict(row, calls=row["calls"] * 2), frozen()["primary"], "combined")


@pytest.mark.parametrize("db", DATABASES)
def test_all_arms_replay_from_individual_calls(db):
    result = report(db)
    assert result == read("cp-summary")[db]
    if db == "leipzig":
        assert result["positive"]["before"]["F"]["support"] == 160
        assert result["controls"]["before"]["F"]["support"] == 0
        assert result["positive"]["patients"] == 10
        assert result["controls"]["patients"] == 29
    for group in result.values():
        for m in group["methods"].values():
            assert m["deferred_fp"] + m["deferred_tp"] + m["unknown_referred"] == m["referred"]
            assert m["referred"] + m["tp"] + m["fp"] + m["unknown_kept"] == group["proposed"]
