"""Check conservative fallback, sequential off-policy support and reviewer mistakes."""

import numpy as np
import pytest
from scripts.cr_report import cohort, frozen, inputs, totals
from scripts.cr_noise import reply, evaluate
from scripts.cr_review import review
from scripts.dro_report import read
from src.conservative_review import gate, verified_queue
from src.review_dr import audit, estimate, logging_probabilities


@pytest.fixture(scope="module")
def cfg():
    return frozen()


def test_stopping_protects_access_hits_conflict_and_uncertainty():
    g = dict(ids=np.array([0, 5, 8]), base=np.array([0, 0, 2]), seed=np.ones(3, bool))
    rule = (0.6, 1, 0.05)

    def ask(history, error=0, mode="conservative"):
        return gate(g, (2, 1.0), history, (0.2, error, None), rule, mode)

    negative = [(0, 0), (1, 0)]
    assert ask(negative) is None
    assert ask(negative[:1]) is not None
    assert ask(negative, error=0.5) is not None
    assert ask(negative, error=0.5, mode="no_margin") is None
    for y in (2, 3, 4):
        assert ask([(0, y), (1, 0)]) is not None
    g["ids"][-1] = 20000
    assert ask(negative) is not None


def test_mixture_has_conditional_overlap_and_corrects_wrong_model():
    paths = {"a": [10, 20], "b": [10, 20, 30], "c": [10, 40]}
    weights = {"a": 0.2, "b": 0.3, "c": 0.5}
    prop = logging_probabilities(paths, weights)
    assert prop["a"] == [1, 0.5, 0.4]
    assert prop["b"] == [1, 0.5, 0.6, 1]
    logs = {
        k: dict(
            actions=v,
            values=[[0.2, 0.1, 0.8]] * len(v),
            rewards=[[1, int(i == 20), int(i == 20)] for i in v],
        )
        for k, v in paths.items()
    }
    result = audit(logs, weights, ["a"] * 2 + ["b"] * 3 + ["c"] * 5)
    for r in result["estimates"].values():
        np.testing.assert_allclose(r["sample"], [r["direct"]] * 2, atol=1e-12)
    with pytest.raises(ValueError):
        logging_probabilities(paths, dict(a=0, b=0.5, c=0.5))
    with pytest.raises(ValueError):
        estimate([10], [[0, 0, 0]], [10], [[1, 0, 0]], [0, 1])


def test_exact_value_corrects_imperfect_propensity_and_stops_at_divergence():
    v = [[2, 1, 1], [1, 1, 1]]
    dr, _ = estimate([10, 20], v, [10, 30], [[1, 0, 0], [1, 0, 0]], [0.2, 0.4, 1])
    np.testing.assert_array_equal(dr, [2, 1, 1])


def test_disagreement_withholds_f_and_uses_one_extra_slot():
    seen = []

    def stream():
        seen.append((yield 9, 1))
        seen.append((yield 4, 0))

    queue = verified_queue({"p": stream()}, 3, True)
    assert next(queue) == ("p", 9, 1)
    assert queue.send(3) == ("p", 9, 2)
    assert queue.send(0) == ("p", 4, 1)
    assert seen == [4]
    with pytest.raises(StopIteration):
        queue.send(3)
    assert seen == [4]


def test_batch_confirmation_and_exhaustion(cfg):
    policy, parent, sources, _ = cfg
    records, _ = inputs("slpdb", sources)
    g, _ = records["slp61"]
    base = np.zeros(g["ids"][-1] + 1, int)
    base[g["ids"]] = g["base"]
    timeline = {"p": (np.arange(len(base)) * 80, base, g, None)}

    def call(answers, budget=2):
        return review(timeline, parent, policy, "conservative", budget, answers, True)[0]

    peak = call([])[1]
    first = ("p", peak, 1, "F")
    row = call([first], 1)
    assert row[5] == 0 and row[2] == row[6]
    assert call([first])[5] == 2
    assert call([first, ("p", peak, 2, "F")])[-1] == "F"
    assert call([first, ("p", peak, 2, "N")])[-1] == row[2]
    with pytest.raises(ValueError):
        call([first, first])


def test_asymmetric_reader_errors():
    scenario = (0.1, 0.02, 0)
    assert reply(3, 0.09, scenario, 0) == 0
    assert reply(3, 0.09, scenario, 6) == 2
    assert reply(3, 0.11, scenario, 0) == 3
    assert reply(4, 0, scenario, 0) == 4
    assert reply(5, 0.01, scenario, 2) == 3
    assert reply(2, 0.025, scenario, 2) == 2


@pytest.mark.parametrize(
    "db", ["edb", "leipzig", "ltdb", "mitdb", "svdb", "ltafdb", "slpdb", "nsrdb_trim"]
)
def test_conservative_replay_and_noise_baseline(cfg, db):
    expected = read("cr-summary")
    row = cohort(db, *cfg)
    assert row == expected["cohorts"][db]
    q = row["methods"]
    for k in ("conservative", "tail", "redundant"):
        assert not q[k]["lost"] and not q[k]["gained"]
        assert q[k]["correct"] == q["economy"]["correct"]
        assert q[k]["minimum"] >= 2 and q[k]["selected"] <= q["economy"]["selected"]
    for r in row["dr"]["estimates"].values():
        assert r["max_weight"] <= 5.00001
        np.testing.assert_allclose(r["expected"], [r["direct"]] * 2, atol=1e-9)
    episodes = evaluate(db, cfg, expected, 2)
    for scenario in episodes.values():
        for policy, draws in scenario.items():
            for costs in draws:
                assert costs[0] <= cfg[0]["budgets"][db]
                assert costs[7] == 0
                if policy == "double":
                    assert costs[1] >= costs[2] + costs[3]


def test_totals_and_reader_summary():
    summary = read("cr-summary")
    assert totals(summary["cohorts"]) == summary["total"]
    assert summary["total"]["conservative"]["selected"] == 496
    assert summary["total"]["redundant"]["selected"] == 492
    stats = read("cr-noise")["all"]
    assert stats["perfect"]["conservative"]["true_f"]["mean"] == 84
    assert (
        stats["moderate"]["double"]["false_f"]["mean"]
        < stats["moderate"]["conservative"]["false_f"]["mean"]
    )
    assert (
        stats["correlated"]["double"]["false_f"]["mean"] > stats["moderate"]["double"]["false_f"]["mean"]
    )


def test_selective_confirmation_charges_only_n_or_v():
    def stream():
        assert (yield 0, 1) == 3
        assert (yield 1, 1) == 3
        assert (yield 2, 1) == 4
        yield 3, 1

    graphs = {"p": {"base": np.array([6, 0, 2, 4])}}
    queue = verified_queue({"p": stream()}, 6, "protected", graphs)
    assert next(queue) == ("p", 0, 1)
    assert queue.send(3) == ("p", 1, 1)
    assert queue.send(3) == ("p", 1, 2)
    assert queue.send(3) == ("p", 2, 1)
    assert queue.send(3) == ("p", 2, 2)
    assert queue.send(2) == ("p", 3, 1)
    with pytest.raises(StopIteration):
        queue.send(3)


def test_cached_replay_matches_live_proposals(cfg):
    from src.conservative_review import proposals
    from scripts.cr_report import Cache

    policy, parent, sources, _ = cfg
    records, _ = inputs("edb", sources)
    cache = Cache({k: g for k, (g, _) in records.items()}, parent, policy)
    for mode in ("conservative", "redundant"):
        for k, (g, y) in records.items():
            direct = proposals(g, parent, policy, mode)
            cached = cache.stream(k, mode)
            a = next(direct, None)
            b = next(cached, None)
            while a is not None:
                assert a == b
                label = int(y[a[0]])
                try:
                    a = direct.send(label)
                except StopIteration:
                    a = None
                try:
                    b = cached.send(label)
                except StopIteration:
                    b = None
            assert b is None
