"""Audit disjoint transfer training, signal invariants and paired changes."""

import json
import numpy as np
import pytest
from scripts.nqr_cache import TARGETS
from scripts.nqr_influence import sources as influence_sources
from scripts.nqr_guard import select as reserve_guard, sources as guard_sources, FILE as GUARD
from scripts.nqr_guard_report import audit as guard_groups, withheld, sources as summary_sources
from scripts.nqr_guard_replay import CASES, sources as guard_replay_sources
from src.nqr_guard import accepts, guarded
from src.nqr_model import fit, project
from scripts.cpt_strict import groups as prior_groups
from scripts.nqr_report import verify_split, sources, table, log, summarize, initial
from scripts.nqr_stress import sources as stress_sources
from scripts.nqr_replay import sources as replay_sources
from scripts.nqr_replication import FILE, select, sources as replication_sources
from scripts.nqr_strict import groups as strict_groups, sources as strict_sources
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.nqr_features import extract, NAMES, FIELDS as FEATURES
from src.nqr import policy, ROUTES, FIELDS
from src.research import REPORT


def test_direct_coupling_and_query_isolation():
    q = np.arange(1, 101) * 360
    q[49] -= 240
    t = np.arange(102 * 250)
    x = np.zeros(len(t))
    for j in q:
        x += np.exp(-(((t - j * 250 / 360) / 4) ** 2))
    peaks = q[[49]]
    calls = np.zeros(len(q), int)
    a, valid = extract(x, 250, q, calls, peaks)
    calls[49] = 2
    b, ok = extract(-2 * x, 250, q, calls, peaks)
    assert valid.all() and ok.all()
    np.testing.assert_allclose(a, b, atol=1e-8)
    assert a[0, FEATURES.index("coupling")] == pytest.approx(1 / 3)
    assert a[0, FEATURES.index("pause")] == pytest.approx(5 / 3)
    assert not extract(x * 0, 250, q, calls, peaks)[1].any()
    assert not extract(x, 250, q, calls + 1, peaks)[1].any()
    with pytest.raises(ValueError):
        extract(x, 250, q, calls, peaks + 1)


def test_invariant_projection_and_class_separation():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, len(NAMES)))
    patient = np.repeat(np.arange(6), 15)
    y = np.tile(np.arange(3), 30)
    x[:, 0] += y * 3
    x[:, 1] += patient * 2
    scores = project(x, fit(x, y, patient))
    np.testing.assert_allclose(scores, project(x, fit(x, y, 10 + patient)), atol=1e-8)
    for j in (0, 1):
        gap = scores[y == 2, j].mean() - scores[y == j, j].mean()
        assert gap == pytest.approx(1.0)
    with pytest.raises(ValueError):
        fit(x, y * 0, patient)


def test_policy_abstains_and_checks_alignment():
    cfg = read("nqr-frozen")
    p = np.arange(6) * 360
    pred = np.array([0, 1, 2, 1, 3, 4])
    x = np.zeros((2, len(FEATURES)))
    ok = np.zeros(2, bool)
    grids, info = policy((p, pred), p[pred == 1], x, ok, cfg)
    assert not info["eligible"].any()
    for grid in grids.values():
        np.testing.assert_equal(grid[0], p)
        np.testing.assert_equal(grid[1], pred)
    with pytest.raises(ValueError):
        policy((p, pred), p[pred == 1] + 1, x, ok, cfg)
    with pytest.raises(ValueError):
        policy((p, pred), p[pred == 1], x, ok, dict(cfg, limits=[1, 2, np.nan]))


def test_frozen_sources_and_split():
    cfg = read("nqr-frozen")
    groups = verify_split(cfg)
    assert len(groups["development"]) == 174 and len(groups["fresh"]) == 48
    assert tuple(cfg["routes"]) == ROUTES and tuple(cfg["design"]) == TARGETS
    assert set(TARGETS) <= set(groups["development"])
    assert cfg["model"]["names"] == NAMES
    assert set(cfg["model"]["patients"]) <= set(read("ibv-bank")["patient"])
    for limit, row in zip(cfg["limits"], cfg["calibration"], strict=True):
        assert row["controls"] and limit >= row["maximum"] + 0.015 - 1e-10
    prior = read("bcm-results")["records"]
    assert not set(groups["fresh"]) & set().union(*prior.values())


def test_held_out_donor_folds_and_perturbations():
    cfg = read("nqr-frozen")
    report = read("nqr-stress")
    assert report["sources"] == stress_sources()
    assert sum(r["patients"] for r in report["donors"]) == 309
    np.testing.assert_equal(
        np.sum([r["counts"] for r in report["donors"]], axis=0), cfg["model"]["counts"]
    )
    for name, r in report["trials"].items():
        for counts in r["references"].values():
            assert sum(counts) == r["retained"] + r["additional"]
    assert report["trials"]["pause_+1"]["references"]["ref36"][1] == 1


def test_reconcile_native_predictions_and_ledgers():
    report = read("nqr-results")
    assert report["sources"] == sources()
    sets = verify_split(read("nqr-frozen"))
    counts = initial()["counts"]
    previous = {k: r for group in prior_groups().values() for k, r in group.items()}
    groups = report["records"]
    for role, rows in groups.items():
        assert set(rows) == set(sets[role])
        assert report["groups"][role] == json.loads(
            json.dumps(summarize(rows), default=lambda v: v.tolist())
        )
        for k, r in rows.items():
            assert len({e[0] for e in r["events"]}) == len(r["events"])
            for e in r["events"]:
                f = dict(zip(FIELDS, e[4:], strict=True))
                assert e[1] in ROUTES and f["ok"] and f["score"] > f["limit"]
            for i, t in enumerate(("36", "54"), 2):
                before, after = r[t]["previous"], r[t]["adaptive"]
                if role == "development":
                    assert before == previous[k][t]["adaptive"]
                cm = np.array(before["cm"])
                if role == "fresh":
                    np.testing.assert_equal(cm.sum(1)[:3], [counts[k][c] for c in "NSV"])
                assert cm[2, 1] == sum(e[i] == "V" for e in r["opportunities"])
                delta = np.bincount(["NSVFQU".index(e[i]) for e in r["events"]], minlength=6)
                delta[4] = 0
                cm[:, 1] -= delta
                cm[:, 2] += delta
                np.testing.assert_equal(cm, after["cm"])
                n = len(r["events"])
                np.testing.assert_equal(np.array(before["calls"]) + [-n, n], after["calls"])
    changed = {k: len(r["events"]) for k, r in groups["development"].items() if r["events"]}
    assert [changed[k] for k in TARGETS] == [90, 21, 36]
    assert sum(changed.values()) == 152
    for kind, render in (("patients", table), ("events", log)):
        assert render(groups) == (REPORT / f"nqr-{kind}.csv").read_text()


def test_raw_replay():
    replay = read("nqr-replay")
    assert replay["sources"] == replay_sources()
    changes = {
        k: [e[0] for e in r["events"]]
        for rows in read("nqr-results")["records"].values()
        for k, r in rows.items()
        if r["events"]
    }
    for k, v in changes.items():
        assert replay["records"][k]["changes"] == v
    expected = {
        k: [e[0] for e in r["events"]]
        for rows in strict_groups().values()
        for k, r in rows.items()
        if r["events"]
    }
    assert set(replay["records"]) == set(expected) | set(changes)
    for k, r in replay["records"].items():
        assert r["strict"] == expected.get(k, [])
    for name, value in replay["reports"].items():
        assert digest(REPORT / f"{name}.json") == value


def test_calibration_influence():
    report = read("nqr-influence")
    assert report["sources"] == influence_sources()
    rows = report["records"]
    assert rows["p08868"]["limits"]["narrow"] is None
    assert rows["p08868"]["retained"] == 0
    assert sum(r["original"] for r in rows.values()) == 137
    assert sum(r["retained"] for r in rows.values()) == 59
    for r in rows.values():
        for counts in r["references"].values():
            assert sum(counts) == counts[2] == r["retained"] + r["additional"]


def test_strict_arm_preserves_initial_holdout_and_targets():
    rows = read("nqr-results")["records"]
    for role, values in rows.items():
        changes = {}
        for k, r in values.items():
            for t in ("36", "54"):
                old = np.array(r[t]["previous"]["cm"])
                new = np.array(r[t]["strict"]["cm"])
                np.testing.assert_equal(old[[0, 1, 3, 4, 5]], new[[0, 1, 3, 4, 5]])
                n = sum(e[-2] > e[-1] + 0.025 for e in r["events"])
                assert new[2, 2] - old[2, 2] == n
                if n:
                    changes[k] = n
        if role == "fresh":
            assert changes == {"p00965": 4, "p08638": 6, "p07685": 1}
        else:
            assert [changes[k] for k in TARGETS] == [78, 20, 34]
            assert sum(changes.values()) == 137
    assert sorted(e[2] for e in rows["fresh"]["p00965"]["events"]) == list("NNSVVVVV")


def test_replication_reservation():
    data = select()
    assert data == json.loads(FILE.read_text())
    assert data["arm"] == "strict"
    assert len({r["hashes"]["dat"] for r in data["records"].values()}) == 36
    assert set(data["records"]) == set(data["roles"])
    assert not set(data["records"]) & set().union(*read("nqr-results")["records"].values())


def test_replication_and_strict_ledgers():
    replication = read("nqr-replication")
    assert replication["sources"] == replication_sources()
    assert set(replication["records"]) == set(select()["records"])
    report = read("nqr-strict")
    assert report["sources"] == strict_sources()
    np.testing.assert_allclose(report["limits"], np.array(read("nqr-frozen")["limits"]) + 0.025)
    rows = strict_groups()
    errors = [(k, e[2], e[3]) for k, r in rows["replication"].items() for e in r["events"]]
    assert errors == [("p04795", "S", "S")] * 12
    assert report["groups"]["replication"] == replication["summary"]
    for name, group in rows.items():
        assert report["groups"][name] == json.loads(
            json.dumps(summarize(group), default=lambda v: v.tolist())
        )
        for r in group.values():
            for j, t in enumerate(("36", "54"), 2):
                cm = np.array(r[t]["previous"]["cm"])
                delta = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
                delta[4] = 0
                cm[:, 1] -= delta
                cm[:, 2] += delta
                np.testing.assert_equal(cm, r[t]["adaptive"]["cm"])
    for kind, render in (("patients", table), ("events", log)):
        assert render(rows) == (REPORT / f"nqr-strict-{kind}.csv").read_text()
        assert (
            render({"replication": rows["replication"]})
            == (REPORT / f"nqr-replication-{kind}.csv").read_text()
        )


def test_guard_requires_both_width_and_an_external_query_match():
    assert not accepts("narrow", 1.1, 0.95)
    assert not accepts("narrow", 1.2, 0.85)
    assert not accepts("narrow", 1.2, -1)
    assert accepts("narrow", 1.2, 0.95)
    with pytest.raises(ValueError):
        accepts("unrecognized", 1.2, 0.95)
    p = np.arange(6) * 360
    before = np.array([0, 1, 1, 2, 1, 1])
    grids = {"previous": (p, before), "strict": (p, np.array([0, 2, 2, 2, 2, 1]))}
    info = dict(width_rel=[1, 1.3, 1.3, 1.4], near_v=[0.95, -1, 0.91, 0.94], route=[0] * 4)
    np.testing.assert_equal(guarded(grids, info)[1], [0, 1, 1, 2, 2, 1])


def test_guard_cohort_is_new():
    data = reserve_guard()
    assert data == json.loads(GUARD.read_text())
    assert len(data["records"]) == 24
    previous = verify_split(read("nqr-frozen"))
    previous["replication"] = select()["records"]
    hashes = {r["hashes"]["dat"] for group in previous.values() for r in group.values()}
    assert len({r["hashes"]["dat"] for r in data["records"].values()} - hashes) == 24
    assert not set(data["records"]) & set().union(
        *previous.values(), read("nqr-frozen")["model"]["patients"]
    )


def test_guarded_results_and_confirmation():
    report = read("nqr-guard")
    assert report["sources"] == guard_sources()
    assert set(report["records"]) == set(reserve_guard()["records"])
    result = read("nqr-guard-summary")
    assert result["sources"] == summary_sources()
    rows = guard_groups()
    assert [len(rows["development"][k]["events"]) for k in TARGETS] == [69, 20, 34]
    assert sum(len(r["events"]) for r in rows["fresh"].values()) == 11
    assert not any(r["events"] for r in rows["replication"].values())
    assert len(rows["replication"]["p04795"]["withheld"]) == 12
    for role, records in rows.items():
        assert result["groups"][role] == json.loads(
            json.dumps(summarize(records), default=lambda v: v.tolist())
        )
        for r in records.values():
            for i, t in enumerate(("36", "54"), 2):
                cm = np.array(r[t]["previous"]["cm"])
                for e in r["events"]:
                    j = "NSVFQU".index(e[i])
                    if j != 4:
                        cm[j, 1] -= 1
                        cm[j, 2] += 1
                np.testing.assert_equal(cm, r[t]["adaptive"]["cm"])
    for name, render in (("patients", table), ("events", log), ("withheld", withheld)):
        assert render(rows) == (REPORT / f"nqr-guard-all-{name}.csv").read_text()
        if name != "withheld":
            assert render({"guard": rows["guard"]}) == (REPORT / f"nqr-guard-{name}.csv").read_text()


def test_guarded_signal_replay():
    r = read("nqr-guard-replay")
    assert r["sources"] == guard_replay_sources()
    assert set(r["records"]) == set(CASES)
    records = {k: row for g in guard_groups().values() for k, row in g.items()}
    for k, row in r["records"].items():
        assert row["changes"] == [e[0] for e in records[k]["events"]]
        assert row["withheld"] == [e[0] for e in records[k]["withheld"]]
