"""Check online rewards, finite allocation and patient-level replay."""

import numpy as np
import pytest
from scripts.cb_freeze import BUDGETS
from scripts.cb_report import frozen, inputs, report, totals
from scripts.cb_review import review
from scripts.dro_report import read
from src.bandit_review import update, schedule, offers, features, prior, sequence, CAP


@pytest.fixture(scope="module")
def cfg():
    return frozen()


@pytest.fixture(scope="module")
def sample(cfg):
    records, _ = inputs("ltdb", cfg[1])
    return records


def test_online_estimate_matches_full_ridge_fit():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(8, 5))
    y = np.array([0, 1, 1, 0, 1, 1, 1, 0])
    warm = rng.normal(size=5)
    inv = np.eye(5) / 3
    theta = warm.copy()
    for row, reward in zip(x, y, strict=True):
        inv, theta = update(inv, theta, row, reward)
    gram = x.T @ x + 3 * np.eye(5)
    np.testing.assert_allclose(inv, np.linalg.inv(gram))
    np.testing.assert_allclose(theta, np.linalg.solve(gram, x.T @ y + 3 * warm))


def test_equal_patient_mass_ignores_patients_with_only_q(sample):
    g, y = sample["14157"]
    records = list(sample.values())
    assert len(prior(records)) == features(g).shape[1]
    assert not np.allclose(prior(records), prior(records, False))
    np.testing.assert_allclose(prior(records), prior(records + [(g, np.full_like(y, 4))]))


def test_two_rounds_and_tiny_budgets():
    def streams():
        return {k: iter_stream(k) for k in ("z", "b", "a")}

    def iter_stream(k):
        for j in range(5 if k != "b" else 1):
            yield j, 1000 if k == "z" else 0

    assert list(schedule(streams(), 0)) == []
    with pytest.raises(ValueError):
        next(schedule(streams(), -1))
    s = schedule(streams(), 6)
    first = next(s)
    trace = [first] + [s.send(0) for _ in range(5)]
    assert trace == [("z", 0), ("a", 0), ("b", 0), ("z", 1), ("a", 1), ("z", 2)]
    with pytest.raises(StopIteration):
        s.send(3)
    s = schedule(streams(), 2, fair=False)
    assert next(s) == ("z", 0) and s.send(0) == ("z", 1)


def test_sequential_rewards_and_empty_graph(sample, cfg):
    g, y = sample["14157"]
    assert "answers" not in g
    a = sequence(g, cfg[0], "economy")
    b = offers(g, cfg[0], "economy")
    i = next(a)
    assert next(b)[0] == i
    other = y.copy()
    other[np.arange(len(y)) != i] = 3
    assert a.send(int(y[i])) == b.send(int(other[i]))[0]
    with pytest.raises(ValueError):
        a.send(7)
    assert list(sequence({"ids": []}, cfg[0])) == []
    with pytest.raises(ValueError):
        next(offers(g, cfg[0], "bad"))


def test_review_rejects_wrong_patient_and_applies_only_explicit_f(sample, cfg):
    records = {}
    for k, (g, _) in list(sample.items())[:2]:
        base = np.zeros(int(g["ids"][-1]) + 1, int)
        base[g["ids"]] = g["base"]
        records[k] = (np.arange(len(base)) * 120, base, g, None)

    def queue(answers):
        return review(records, cfg[0], "economy", 2, answers)

    (first,) = queue([])
    assert first[2] == first[-1] and first[4] == 1
    k, peak = first[:2]
    with pytest.raises(ValueError):
        queue([("other", peak, "F")])
    with pytest.raises(ValueError):
        queue([(k, peak + 1, "F")])
    with pytest.raises(ValueError):
        queue([(k, peak, "f")])
    answers = [(k, peak, "F")]
    accepted, pending = queue(answers)
    assert accepted[-1] == "F" and pending[0] != k
    final = queue([*answers, (*pending[:2], "Q")])
    assert final[1][2] == final[1][-1] and not any(r[4] for r in final)
    with pytest.raises(ValueError):
        queue(answers * 2)


@pytest.mark.parametrize("db", list(BUDGETS))
def test_cohort_replay(db, cfg):
    result = report(db, *cfg)
    assert result == read("cb-summary")["cohorts"][db]
    q = result["methods"]
    for mode, r in q.items():
        assert r["selected"] <= BUDGETS[db]
        assert r["protected"] and r["precision_preserved"] and not r["added_fp"]
        assert sum(r["hits"].values()) == r["correct"]
        for trace in r["requests"].values():
            assert len(set(trace)) == len(trace) <= CAP
        if mode not in ("no_fairness", "coverage", "outreach", "diverse"):
            assert r["minimum"] >= 2
    if db in ("leipzig", "edb", "ltdb"):
        comparator = q["outreach" if db == "ltdb" else "coverage"]
        assert q["economy"]["correct"] == comparator["correct"]
        assert q["economy"]["selected"] == comparator["selected"]
        assert q["economy"]["patients"] == comparator["patients"] + int(db != "ltdb")
        assert len(result["leave_one_out"]["omitted"]) == result["patients"]


def test_aggregate_workload_and_controls():
    r = read("cb-summary")
    assert r["all"] == totals(r["cohorts"], BUDGETS)
    assert r["external"] == totals(r["cohorts"], ["edb", "leipzig"])
    assert r["all"]["economy"][:5] == [499, 84, 30, 0, 149]
    assert r["all"]["no_fairness"][3] > 0
