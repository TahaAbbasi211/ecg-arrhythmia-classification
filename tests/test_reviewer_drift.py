"""Online alarm causality, decision limits, budget accounting and archived replay."""

import numpy as np
import pytest

from scripts.dro_report import read
from scripts.rc_review import review
from scripts.rd_report import FIELDS, block, cohort, setup, timeline
from scripts.verify_assets import digest
from src.research import REPORT
from src.reviewer_consensus import Case, posterior
from src.reviewer_drift import DiverseMonitor, Monitor, RULE, guarded_queue, lower_probability, pool_for

RATES = (0.90, 0.02)
POOL = dict(A=RATES, B=RATES)
READERS = {"nv": POOL, "other": POOL}


@pytest.mark.parametrize("p,answer", [(0.01, 3), (0.99, 2)])
def test_two_sided_monitor_ignores_unknown_and_latches(p, answer):
    m = Monitor()
    m.observe(p, RATES, 4, 1)
    assert m.count == 0
    for j in range(2, 7):
        m.observe(p, RATES, answer, j)
    assert m.alarm_at is None
    m.observe(p, RATES, answer, 7)
    assert m.alarm_at == 7
    m.observe(p, RATES, answer, 8)
    assert m.alarm_at == 7
    assert set(pool_for(POOL, dict(A=m, B=Monitor()))) == {"B"}
    assert pool_for(POOL, dict(A=m, B=m)) == POOL


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("first", [False, True])
def test_worst_case_evidence(positive, first):
    for p in (0.01, 0.5, 0.99):
        bound = lower_probability(p, RATES, positive, True, first)
        for copy in (0, 0.25, 0.5):
            assert 0 < bound <= posterior(p, RATES, positive, copy, first)


def toy(base, budget, mode="guarded", prior=0.02):
    def stream():
        for i in range(len(base)):
            yield i, 0.5

    cases, monitors = [], {}
    queue = guarded_queue(
        {"k": stream()},
        {"k": {"base": base}},
        lambda *args: prior,
        budget,
        READERS,
        cases,
        monitors,
        mode,
    )
    return queue, cases, monitors


def test_alarm_only_affects_future_requests_and_q_is_not_evidence():
    queue, cases, monitors = toy([0] * 8, 8)
    request = next(queue)
    for answer in (3, 3, 4, 3, 3, 3, 3):
        assert request[1:] == ("A", 1)
        request = queue.send(answer)
    assert monitors["A"].alarm_at == 7 and request[1:] == ("B", 1)
    with pytest.raises(StopIteration):
        queue.send(0)
    assert len(cases) == 8


def test_repeated_record_cannot_force_alarm_in_balanced_monitor():
    m = DiverseMonitor()
    for i in range(10):
        m.observe_case(Case("same", i, 0.01, "A", 3), RATES, i + 1)
    assert m.count == 1 and m.alarm_at is None
    for i in range(5):
        m.observe_case(Case(str(i), 0, 0.01, "A", 3), RATES, 11 + i)
    assert m.alarm_at == 15


def test_supported_split_needs_two_prior_positive_beats_and_high_lower_bound():
    for mode, replies, should_ask in [
        ("balanced", (3, 3), False),
        ("supported", (0, 3), False),
        ("supported", (3, 3), True),
    ]:
        queue, cases, _ = toy([0, 0, 2], 4, mode, 0.95)
        next(queue)
        for y in replies:
            queue.send(y)
        if should_ask:
            assert queue.send(2) == (cases[2], "B", 2)
            with pytest.raises(StopIteration):
                queue.send(3)
            assert cases[2].accepted and cases[2].score >= 0.85
        elif replies[0] == 0:
            # The first N is eligible for a repeat. The V lacks two supporting votes.
            assert queue.send(2) == (cases[0], "B", 2)
            with pytest.raises(StopIteration):
                queue.send(0)
            assert cases[2].second is None and not cases[2].accepted
        else:
            with pytest.raises(StopIteration):
                queue.send(2)
            assert not cases[2].accepted


@pytest.mark.parametrize("answer,accepted", [(0, False), (2, False), (4, False), (3, True)])
def test_second_vote_and_v_veto(answer, accepted):
    queue, cases, _ = toy([2, 0, 0], 4)
    next(queue)
    queue.send(3)
    queue.send(0)
    assert queue.send(0) == (cases[0], "B", 2)
    assert not cases[0].accepted
    with pytest.raises(StopIteration):
        queue.send(answer)
    assert cases[0].accepted is accepted


def test_even_exhausted_budget_applies_guards():
    for mode, expected in [("guarded", False), ("audit", True), ("lock_v", False)]:
        queue, cases, _ = toy([2, 0, 0], 3, mode)
        next(queue)
        queue.send(3)
        queue.send(0)
        with pytest.raises(StopIteration):
            queue.send(0)
        assert cases[0].accepted is expected
    queue, _, _ = toy([1], 1)
    with pytest.raises(ValueError):
        next(queue)
    queue, _, _ = toy([0], 0)
    assert next(queue, None) is None


def test_drift_simulator_does_not_change_audits():
    cfg, parent, _ = setup()
    readers, static, _ = timeline("moderate", 100, cfg, parent)
    audited, abrupt, t = timeline("abrupt", 100, cfg, parent)
    assert t == 35 and readers == audited
    assert static[:t] == abrupt[:t]
    assert static[t]["nv", "B"] == abrupt[t]["nv", "B"]
    assert static[t]["nv", "A"] != abrupt[t]["nv", "A"]
    _, gradual, t = timeline("gradual", 100, cfg, parent)
    assert static[t]["nv", "A"][1] < gradual[t]["nv", "A"][1] < gradual[-1]["nv", "A"][1]
    assert gradual[-1]["nv", "A"][1] == pytest.approx(0.14)


def test_monitored_csv_rejects_mismatched_identity():
    _, _, records, _ = cohort("slpdb")
    g, _ = records["slp61"]
    base = np.zeros(g["ids"][-1] + 1, int)
    base[g["ids"]] = g["base"]
    data = {"p": (np.arange(len(base)) * 80, base, g, None)}
    row = review(data, 1, READERS, [], "lock_v")[0]
    assert row[9:] == ["A", 1, "PENDING", 0]
    with pytest.raises(ValueError):
        review(data, 1, READERS, [("p", row[1], 1, "B", "F")], "lock_v")
    result = review(data, 1, READERS, [("p", row[1], 1, "A", "F")], "lock_v")[0]
    assert result[9:11] == ["", 0] and result[11] != "PENDING"


@pytest.mark.parametrize(
    "db", ["edb", "leipzig", "ltdb", "mitdb", "svdb", "ltafdb", "slpdb", "nsrdb_trim"]
)
def test_chunk_reproducibility_and_record_caps(db):
    cfg, _, _ = setup()
    whole, change, before = block((db, False, 0, 2))
    suffix, _, _ = block((db, False, 1, 2))
    np.testing.assert_array_equal(whole[:, :, 1:], suffix)
    assert whole[:, :, :, FIELDS.index("reads")].max() <= cfg["budgets"][db]
    assert not change[:, :, 1, 1].any()
    assert not change[:, cfg["modes"].index("lock_v"), :, 2].any()
    assert (2 * before + change >= 0).all()
    assert not change.sum(axis=-1).any()


def test_archived_invariants():
    cfg, _, _ = setup()
    report = read("rd-summary")
    assert report["frozen"] == digest(REPORT / "rd-frozen.json")
    assert cfg["rule"] == RULE
    for part in ("primary", "repeat", "fresh"):
        data = report[part]
        for name, methods in data["all"].items():
            for mode, r in methods.items():
                assert r["reads"] <= 499 and r["access_two"] == 149 and r["harm_s"] == 0
                if mode not in ("residual2", "supported"):
                    assert r["v_split_added"] == 0
                if mode != "conservative":
                    assert r["patients"] == methods["residual2"]["patients"] - r["lost"] + r["gained"]
                for key in FIELDS[:9]:
                    assert r[key] == sum(db[name][mode][key] for db in data["cohorts"].values())
            assert methods["lock_v"]["harm_v"] == 0
            assert methods["static"]["alarm_a"] == 0


def test_matched_comparison():
    extra = read("rd-comparison")
    assert extra["frozen"] == digest(REPORT / "rd-frozen.json")
    for methods in extra["comparison"]["all"].values():
        control = methods["matched"]
        assert control["alarm_a"] == control["alarm_b"] == 0
        for mode in ("balanced", "screened"):
            r = methods[mode]
            assert r["reads"] <= 499 and r["access_two"] == 149 and r["v_split_added"] == 0
            for key, stats in r["vs_matched"].items():
                assert stats["mean"] == r[key] - control[key]
    for mode, expected in [("screened", 0), ("matched", 0), ("balanced", 2)]:
        queue, cases, monitors = toy([0, 0], 2, mode)
        next(queue)
        queue.send(3)
        with pytest.raises(StopIteration):
            queue.send(0)
        assert [c.reader for c in cases] == ["A", "B"]
        assert sum(m.count for m in monitors.values()) == expected
