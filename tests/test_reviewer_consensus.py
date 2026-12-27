"""Reader-specific priors, bounded review, and paired simulation regressions."""

import numpy as np
import pytest

from scripts.cr_report import frozen, inputs
from scripts.dro_report import read
from scripts.rc_report import evaluate, panel, settings, summarize
from scripts.rc_review import review
from scripts.verify_assets import digest
from src.research import REPORT
from src.reviewer_consensus import choose, posterior, reliability, route


def test_audit_shrinkage_and_reader_selection():
    rows = [(r, g, 9, 1, 0, 20) for g in ("nv", "other") for r in ("A", "B")]
    readers = reliability(rows)
    assert readers["nv"]["A"] == (10 / 12, 1 / 22)
    for invalid in [
        rows[:2],
        rows + rows[:1],
        [("A", "nv", 0, 0, 0, 1), *rows[1:]],
        [("A", "nv", -1, 3, 5, 7), *rows[1:]],
    ]:
        with pytest.raises(ValueError):
            reliability(invalid)
    pool = {"a": (0.9, 0.05), "b": (0.7, 0.01)}
    assert choose(pool, 0.01) == "b"
    assert choose(pool, 0.9) == "a"
    assert choose(pool, 0.9, "a") == "b"


def test_correlated_evidence_and_disagreement():
    pair = (0.9, 0.1)
    first = posterior(0.1, pair)
    assert first == pytest.approx(0.5)
    assert posterior(first, pair, copy=0.5) < posterior(first, pair)
    assert posterior(first, pair, False, 0.5) == pytest.approx(0.1)
    assert posterior(0.5, pair, True, 0.5, False) == pytest.approx(0.9)
    with pytest.raises(ValueError):
        posterior(0.1, pair, True, 1)


def example(mode="adaptive", budget=30, p=0.02, n=2):
    observed = []
    cases = []

    def stream():
        for i in range(n):
            observed.append((yield i, 1))

    readers = {"nv": {"a": (0.9, 0.02), "b": (0.9, 0.02)}}
    queue = route(
        {"p": stream()},
        {"p": {"base": [0] * n}},
        lambda *args: p,
        budget,
        readers,
        settings()["rule"],
        cases,
        mode,
    )
    return queue, cases, observed


def test_second_reader_changes_history_and_respects_reserve():
    queue, cases, seen = example()
    assert next(queue)[1:] == ("a", 1)
    assert queue.send(3)[1:] == ("b", 2)
    assert not cases[0].accepted
    assert queue.send(2)[2] == 1
    assert seen == [4] and not cases[0].accepted
    with pytest.raises(StopIteration):
        queue.send(4)
    queue, cases, _ = example(budget=2)
    next(queue)
    assert queue.send(3)[2] == 1
    with pytest.raises(StopIteration):
        queue.send(0)
    assert cases[0].accepted and cases[0].second is None


def test_delayed_audit_keeps_history_and_discounts_second_vote():
    queue, cases, seen = example("deferred", 3)
    next(queue)
    assert queue.send(3)[2] == 1
    assert queue.send(0) == (cases[0], "b", 2)
    assert seen == [3, 0]
    with pytest.raises(StopIteration):
        queue.send(3)
    expected = (0.02 * 0.9 * 0.925) / (0.02 * 0.9 * 0.925 + 0.98 * 0.02 * 0.265)
    assert cases[0].accepted and cases[0].score == pytest.approx(expected)


def test_last_slot_audits_the_riskiest_positive():
    cases = []
    readers = {"nv": {"a": (0.9, 0.02), "b": (0.9, 0.02)}}

    def proposals():
        yield 0, 1
        yield 1, 1

    queue = route(
        {"p": proposals()},
        {"p": {"base": [0, 2]}},
        lambda k, h, i: [0.1, 0.01][i],
        3,
        readers,
        settings()["rule"],
        cases,
        "deferred",
    )
    next(queue)
    queue.send(3)
    assert queue.send(3) == (cases[1], "b", 2)
    with pytest.raises(StopIteration):
        queue.send(4)
    assert cases[0].accepted and not cases[1].accepted


def test_residual_requires_explicit_positive_and_high_posterior():
    queue, cases, _ = example("residual", 2, 0.85, 1)
    next(queue)
    assert queue.send(0)[1:] == ("b", 2)
    with pytest.raises(StopIteration):
        queue.send(3)
    assert cases[0].accepted and cases[0].score > 0.75
    queue, cases, _ = example("residual", 2, 0.85, 1)
    next(queue)
    queue.send(0)
    with pytest.raises(StopIteration):
        queue.send(4)
    assert not cases[0].accepted


def test_audited_batch_rejects_repeated_reader_and_hides_pending_decisions():
    records, _ = inputs("slpdb", frozen()[2])
    g, _ = records["slp61"]
    base = np.zeros(g["ids"][-1] + 1, int)
    base[g["ids"]] = g["base"]
    data = {"p": (np.arange(len(base)) * 80, base, g, None)}
    pool = {"A": (0.98, 0.2), "B": (0.98, 0.2)}

    def call(answers):
        return review(data, 30, {"nv": pool, "other": pool}, answers, "adaptive")

    request = call([])[0]
    first = ("p", request[1], 1, "A", "F")
    row = call([first])[0]
    assert row[-3:] == ["B", 2, "PENDING"]
    with pytest.raises(ValueError):
        call([first, ("p", request[1], 2, "A", "F")])
    answers = [first, ("p", request[1], 2, "B", "N")]
    while True:
        rows = call(answers)
        q = next((r for r in rows if r[-2]), None)
        if q is None:
            break
        answers.append((q[0], q[1], q[-2], q[-3], "N"))
    assert rows[0][-1] == request[2]
    with pytest.raises(ValueError):
        call(answers + [first])


def test_shifted_audits_do_not_leak_simulator_rates():
    cfg = settings()
    a, b = [panel(cfg["scenarios"][name], cfg) for name in ("specialists", "swapped")]
    assert a[0] == b[0] and a[1] != b[1]
    assert a[1]["nv", "A"] == b[1]["nv", "B"]


@pytest.mark.parametrize(
    "db", ["edb", "leipzig", "ltdb", "mitdb", "svdb", "ltafdb", "slpdb", "nsrdb_trim"]
)
def test_routing_budget_and_archived_access(db):
    expected = read("rc-summary")
    cap = frozen()[0]["budgets"][db]
    trials = evaluate(db, 2)
    assert summarize(trials)["perfect"] == expected["cohorts"][db]["perfect"]
    for methods in trials.values():
        for mode, rows in methods.items():
            for j, r in enumerate(rows):
                assert r[1] <= r[0] <= cap
                assert r[7] == 0
                if mode != "baseline":
                    assert r[11] + r[12] + r[1] == r[0]
                if mode in ("residual", "residual2", "deferred"):
                    assert r[0] - r[1] == methods["single"][j][0]


def test_results_cross_checks():
    s = read("rc-summary")
    assert s["frozen"] == digest(REPORT / "rc-frozen.json")
    assert s["draws"] == 256
    assert s["repeat_draws"] == 512
    for r in s["repeat"].values():
        assert r["access_two"] == 149 and r["reads"] <= 499
    for name, methods in s["all"].items():
        for mode, r in methods.items():
            assert r["access_two"] == 149 and r["reads"] <= 499
            if mode != "baseline":
                assert (
                    r["patients"]
                    == methods["baseline"]["patients"] + r["gained_vs_baseline"] - r["lost_vs_baseline"]
                )
            for key in ("reads", "true_f", "false_f", "patients"):
                assert r[key] == sum(db[name][mode][key] for db in s["cohorts"].values())
    m = s["all"]["moderate"]
    assert m["adaptive"]["false_f"] < m["baseline"]["false_f"]
    assert m["adaptive"]["true_f"] < m["baseline"]["true_f"]
    assert s["all"]["swapped"]["adaptive"]["false_f"] > m["baseline"]["false_f"]
