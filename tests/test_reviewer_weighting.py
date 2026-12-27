"""Cross-check robust allocations, class guards, causal updates and paired reports."""

import numpy as np
import pytest
from scipy.optimize import linprog

from scripts.dro_report import read
from scripts.rc_review import review
from scripts.rd_report import cohort, timeline
from scripts.rw_report import block, frozen, KEYS, PAIRS
from scripts.verify_assets import digest
from src.research import REPORT
from src.reviewer_weighting import Evidence, PARAMS, adjusted, minimax, weighted_queue, weights

RATES = (0.9, 0.02)
POOL = {"a": RATES, "b": RATES}
READERS = {"nv": POOL, "other": POOL}


@pytest.mark.parametrize("radius", [0, 0.18, 1])
def test_minimax_matches_independent_linear_program(radius):
    rng = np.random.default_rng(42)
    for n in (2, 3, 7):
        for _ in range(5):
            costs = rng.uniform(0.01, 0.2, n)
            delta = rng.uniform(0.03, 0.3, n)
            target = linprog(
                np.r_[costs, radius],
                A_ub=np.c_[np.diag(delta), -np.ones(n)],
                b_ub=np.zeros(n),
                A_eq=[np.r_[np.ones(n), 0]],
                b_eq=[1],
            )
            assert target.success
            mix = minimax(dict(enumerate(costs)), dict(enumerate(delta)), radius)
            x = np.array([mix[i] for i in range(n)])
            assert min(x) >= 0 and x.sum() == pytest.approx(1)
            assert costs @ x + radius * max(delta * x) == pytest.approx(target.fun)


def test_weight_floor_and_reader_permutation():
    q = {"a": 0.95, "b": 0.05}
    x = weights(POOL, q, 0.1, 2, "robust")
    assert x["a"] >= PARAMS["probe"] / 2 and x["b"] > x["a"]
    assert weights(POOL, {"a": 0.05, "b": 0.95}, 0.1, 2, "robust") == dict(a=x["b"], b=x["a"])
    assert weights(POOL, {"a": 0.12, "b": 0.1}, 0.1, 2, "robust") == dict(a=0.5, b=0.5)
    assert weights(POOL, {"a": 0.12, "b": 0.1}, 0.1, 2, "no_dro")["a"] < 0.5
    with pytest.raises(ValueError):
        minimax({"a": 1}, {"a": 0}, 0.1)


def test_adaptation_uses_only_eligible_prior_observations_and_can_recover():
    e = Evidence()
    h = [(0, 0)]
    for y, hist in ((4, h), (3, []), (3, [(1, 4)])):
        e.observe("p", 0.05, RATES, y, hist)
    assert e.probability() == pytest.approx(PARAMS["prior"])
    e.observe("p", 0.05, RATES, 3, h)
    elevated = e.probability()
    assert elevated > PARAMS["prior"]
    se, fp = adjusted(RATES, elevated)
    assert se < RATES[0] and fp > RATES[1]
    e.observe("p", 0.05, RATES, 3, h)
    assert e.probability() == elevated
    for j in range(15):
        e.observe(str(j), 0.05, RATES, 0, h)
    assert e.probability() < elevated


def trial(base, budget, mode="robust"):
    def proposals():
        for i in range(3):
            yield i, 0.5

    cases = []
    gen = weighted_queue(
        {"p": proposals()},
        {"p": {"base": [base, 0, 0]}},
        lambda *args: 0.04,
        budget,
        READERS,
        cases,
        frozen()[1],
        mode,
    )
    next(gen)
    gen.send(3)
    gen.send(0)
    return gen, cases


@pytest.mark.parametrize(
    "base,mode,accepted", [(2, "robust", False), (0, "robust", True), (2, "no_limits", True)]
)
def test_budget_does_not_bypass_required_confirmation(base, mode, accepted):
    gen, cases = trial(base, 3, mode)
    with pytest.raises(StopIteration):
        gen.send(0)
    assert cases[0].accepted is accepted
    assert cases[0].needs_confirmation is (not accepted)


@pytest.mark.parametrize("second", [0, 1, 2, 3, 4, 5])
def test_v_guard_disagreement_and_abstention(second):
    gen, cases = trial(2, 4)
    case, r, stage = gen.send(0)
    assert case == cases[0] and stage == 2 and r != case.reader
    assert case.needs_confirmation and not case.accepted
    with pytest.raises(StopIteration):
        gen.send(second)
    assert case.accepted is (second == 3)


@pytest.mark.parametrize("mode", ["robust", "pooled", "corroborated"])
def test_cli_records_weight_at_time_of_request(mode):
    g, _ = cohort("slpdb")[2]["slp61"]
    base = np.zeros(g["ids"][-1] + 1, int)
    base[g["ids"]] = g["base"]
    data = {"p": (np.arange(len(base)) * 80, base, g, None)}
    row = review(data, 2, READERS, [], mode)[0]
    assert row[9:12] == ["a", 1, "PENDING"] and row[12:] == [0.5, 0.1, 0]
    with pytest.raises(ValueError):
        review(data, 2, READERS, [("p", row[1], 1, "b", "F")], mode)
    updated = review(data, 2, READERS, [("p", row[1], 1, "a", "F")], mode)
    assert updated[0][12:14] == row[12:14]


def test_seeded_assignment_replays_and_keeps_equal_exposure():
    def run(seed):
        def proposals():
            for i in range(10):
                yield i, 0.5

        cases = []
        q = weighted_queue(
            {"p": proposals()},
            {"p": {"base": [2] * 10}},
            lambda *args: 0.4,
            10,
            READERS,
            cases,
            {},
            "symmetric",
            seed,
        )
        next(q)
        with pytest.raises(StopIteration):
            for _ in range(10):
                q.send(2)
        return [c.reader for c in cases]

    assert run(0) == run(0) and run(0) != run(1)
    assert all(run(seed).count("a") == 5 for seed in range(20))


def test_reversed_drift_is_paired():
    cfg, _, rd, rc = frozen()
    for pair in PAIRS.values():
        a, x, i = timeline(pair[0], 100, rd, rc)
        b, y, j = timeline(pair[1], 100, rd, rc)
        assert i == j and a == b
        for left, right in zip(x, y, strict=True):
            for group in ("nv", "other"):
                assert left[group, "A"] == right[group, "B"]
                assert left[group, "B"] == right[group, "A"]
    assert sum(cfg["budgets"].values()) == 499


@pytest.mark.parametrize(
    "db", ["edb", "leipzig", "ltdb", "mitdb", "svdb", "ltafdb", "slpdb", "nsrdb_trim"]
)
def test_chunk_and_budget(db):
    cfg = frozen()[0]
    rows, deltas, before = block((db, 14, 0, 2))
    suffix, _, _ = block((db, 14, 1, 2))
    np.testing.assert_array_equal(rows[:, :, 1:], suffix)
    assert rows[:, :, :, 0].max() <= cfg["budgets"][db]
    assert (2 * before + deltas >= 0).all() and not deltas.sum(-1).any()
    assert not deltas[:, :, :, 1].any()


@pytest.mark.parametrize("other,expected", [(0, False), (2, True)])
def test_corroboration_requires_matching_original_class(other, expected):
    def stream():
        for i in range(3):
            yield i, 0.5

    cases = []
    queue = weighted_queue(
        {"p": stream()},
        {"p": {"base": [2, other, 0]}},
        lambda *args: 0.04,
        3,
        READERS,
        cases,
        frozen()[1],
        "corroborated",
    )
    next(queue)
    queue.send(3)
    queue.send(2)
    with pytest.raises(StopIteration):
        queue.send(0)
    assert cases[0].needs_confirmation is expected
    assert cases[0].accepted is not expected


@pytest.mark.parametrize("file", ["rw-summary", "rw-challenge", "rw-symmetry"])
def test_replay_totals_and_identity_gaps(file):
    result = read(file)
    assert result["frozen"] == digest(REPORT / "rw-frozen.json")
    seeds = {"rw-summary": frozen()[0]["streams"], "rw-challenge": [15, 16], "rw-symmetry": [17]}
    for seed in seeds[file]:
        data = result[str(seed)]
        for name, methods in data["all"].items():
            for mode, r in methods.items():
                assert r["access_two"] == 149 and r["harm_s"] == 0 and r["reads"] <= 499
                assert r["patients"] == methods["screened"]["patients"] - r["lost"] + r["gained"]
                for key in KEYS:
                    assert r[key] == sum(db[name][mode][key] for db in data["cohorts"].values())
        for name, (a, b) in PAIRS.items():
            for mode, metrics in data["dependence"][name].items():
                for key in ("harm_v", "false_f", "true_f", "patients", "V"):
                    x, y = data["all"][a][mode][key], data["all"][b][mode][key]
                    assert metrics[key]["gap"] == abs(x - y)
                    if key != "V":
                        assert metrics[key]["mean_paired_gap"] >= metrics[key]["gap"]
