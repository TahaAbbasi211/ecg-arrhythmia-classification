"""Audit disjoint transfer training, signal invariants and paired changes."""

import json
import numpy as np
import pytest
from scripts.cpt_cache import TARGETS
from scripts.cpt_crossfit import folds, sources as crossfit_sources
from scripts.cpt_report import verify_split, sources, table, log, summarize, LATER
from scripts.cpt_stress import sources as stress_sources
from scripts.cpt_replay import sources as replay_sources
from scripts.cpt_replication import FILE, select, sources as replication_sources
from scripts.cpt_strict import groups as strict_groups, sources as strict_sources
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.cpt_features import extract, NAMES
from src.cpt import policy, ROUTES, FIELDS
from src.research import REPORT


def test_direct_detection_needs_no_patient_labels_or_prototypes():
    q = np.arange(1, 21) * 360
    t = np.arange(22 * 250)
    x = np.zeros(len(t))
    for j in range(1, 21):
        x += np.exp(-(((t - j * 250) / (9 if j == 10 else 4)) ** 2))
    a, ok = extract(x, 250, q, q)
    b, valid = extract(-2 * x, 250, q, q)
    np.testing.assert_equal(ok, valid)
    np.testing.assert_allclose(a, b, atol=1e-8)
    assert a[9, NAMES.index("relative_span")] > 1.5
    assert not ok[0] and not ok[-1]
    assert not extract(x, 250, q, q + 8)[1].any()
    assert not extract(x * 0, 250, q, q)[1].any()
    with pytest.raises(ValueError):
        extract(x, 250, q[::-1], q)


def test_policy_abstains_and_checks_alignment():
    cfg = read("cpt-frozen")
    p = np.arange(6) * 360
    pred = np.array([0, 1, 2, 1, 3, 4])
    x = np.zeros((2, len(NAMES)))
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
    cfg = read("cpt-frozen")
    groups = verify_split(cfg)
    assert len(groups["development"]) == 72 and len(groups["fresh"]) == 66
    assert tuple(cfg["routes"]) == ROUTES and tuple(cfg["design"]) == TARGETS
    assert set(TARGETS) <= set(groups["development"])
    assert cfg["model"]["names"] == NAMES
    assert set(cfg["model"]["patients"]) == set(read("ibv-bank")["patient"])
    for limit, row in zip(cfg["limits"], cfg["calibration"], strict=True):
        assert row["controls"] and limit >= row["maximum"] + 0.01 - 1e-10
    prior = read("bcm-results")["records"]
    assert not set(groups["fresh"]) & set().union(*prior.values())


def test_held_out_donor_folds_and_negative_envelope():
    cfg = read("cpt-frozen")
    report = read("cpt-stress")
    assert report["sources"] == stress_sources()
    assert sum(r["patients"] for r in report["donors"]) == 310
    np.testing.assert_equal(
        np.sum([r["counts"] for r in report["donors"]], axis=0), cfg["model"]["counts"]
    )
    for name, r in report["trials"].items():
        for counts in r["references"].values():
            assert sum(counts) == r["retained"] + r["additional"]
            if not name.startswith("combined"):
                assert sum(counts) == counts[2]


def test_reconcile_native_predictions_and_ledgers():
    report = read("cpt-results")
    assert report["sources"] == sources()
    sets = verify_split(read("cpt-frozen"))
    counts = json.loads(LATER.read_text())["counts"]
    prior = read("bcm-results")["records"]
    previous = prior["native_development"] | prior["native_fresh"]
    groups = report["records"]
    for role, rows in groups.items():
        assert set(rows) == set(sets[role])
        assert report["groups"][role] == json.loads(
            json.dumps(summarize(rows), default=lambda v: v.tolist())
        )
        for k, r in rows.items():
            ref = counts[sets[role][k]["segment"]]
            assert len({e[0] for e in r["events"]}) == len(r["events"])
            for e in r["events"]:
                f = dict(zip(FIELDS, e[4:], strict=True))
                assert e[1] in ROUTES and f["ok"] and f["score"] > f["limit"]
            for i, t in enumerate(("36", "54"), 2):
                before, after = r[t]["previous"], r[t]["adaptive"]
                if role == "development":
                    assert before == previous[k][t]["adaptive"]
                cm = np.array(before["cm"])
                np.testing.assert_equal(cm.sum(1)[:3], [ref[c] for c in "NSV"])
                assert cm[2, 1] == sum(e[i] == "V" for e in r["opportunities"])
                delta = np.bincount(["NSVFQU".index(e[i]) for e in r["events"]], minlength=6)
                delta[4] = 0
                cm[:, 1] -= delta
                cm[:, 2] += delta
                np.testing.assert_equal(cm, after["cm"])
                n = len(r["events"])
                np.testing.assert_equal(np.array(before["calls"]) + [-n, n], after["calls"])
    changed = {k: len(r["events"]) for k, r in groups["development"].items() if r["events"]}
    assert changed == dict(zip(TARGETS, [49, 16, 9], strict=True))
    for kind, render in (("patients", table), ("events", log)):
        assert render(groups) == (REPORT / f"cpt-{kind}.csv").read_text()


def test_raw_replay():
    replay = read("cpt-replay")
    assert replay["sources"] == replay_sources()
    changes = {
        k: [e[0] for e in r["events"]]
        for rows in read("cpt-results")["records"].values()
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


def test_frozen_failure_and_stricter_comparison():
    rows = read("cpt-results")["records"]
    fresh = rows["fresh"]
    assert [(k, e[:4]) for k, r in fresh.items() for e in r["events"]] == [
        ("p02131", [372215, "broadened", "S", "S"])
    ]
    for t in ("36", "54"):
        assert all(r[t]["previous"] == r[t]["strict"] for r in fresh.values())
        changed = {}
        for k, r in rows["development"].items():
            old = np.asarray(r[t]["previous"]["cm"])
            new = np.asarray(r[t]["strict"]["cm"])
            np.testing.assert_equal(old[[0, 1, 3, 4, 5]], new[[0, 1, 3, 4, 5]])
            if not np.array_equal(old, new):
                changed[k] = new[2, 2] - old[2, 2]
        assert changed == dict(zip(TARGETS, [46, 16, 5], strict=True))


def test_replication_reservation():
    data = select()
    assert data == json.loads(FILE.read_text())
    assert data["arm"] == "strict"
    assert len({r["hashes"]["dat"] for r in data["records"].values()}) == 36
    assert set(data["records"]) == set(data["roles"])
    assert not set(data["records"]) & set().union(*read("cpt-results")["records"].values())


def test_replication_and_strict_ledgers():
    replication = read("cpt-replication")
    assert replication["sources"] == replication_sources()
    assert set(replication["records"]) == set(select()["records"])
    report = read("cpt-strict")
    assert report["sources"] == strict_sources()
    np.testing.assert_allclose(report["limits"], np.array(read("cpt-frozen")["limits"]) + 0.025)
    rows = strict_groups()
    extra = rows["replication"]
    assert [(k, e[:4]) for k, r in extra.items() for e in r["events"]] == [
        ("p00267", [1053421, "inverted", "Q", "Q"])
    ]
    for r in extra.values():
        for t in ("36", "54"):
            assert r[t]["previous"]["cm"] == r[t]["adaptive"]["cm"]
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
        assert render(rows) == (REPORT / f"cpt-strict-{kind}.csv").read_text()
        assert (
            render({"replication": rows["replication"]})
            == (REPORT / f"cpt-replication-{kind}.csv").read_text()
        )


def test_exploratory_native_crossfit():
    report = read("cpt-crossfit")
    assert report["sources"] == crossfit_sources()
    groups = strict_groups()
    keys = [k for g in groups.values() for k in g]
    allocation = folds(keys)
    assert len(set(keys)) == len(report["records"]) == 174
    assert not set(keys) & set(read("cpt-frozen")["model"]["patients"])
    assert report["minimum_votes"] == 4
    assert {(f["test"], f["calibration"]) for f in report["fits"]} == {
        (i, j) for i in range(5) for j in range(5) if i != j
    }
    for f in report["fits"]:
        assert f["controls"] > 0 and f["limit"] > f["maximum"]
    for group in groups.values():
        for k, r in group.items():
            row = report["records"][k]
            assert row["fold"] == allocation[k] and row["candidates"] == r["candidates"]
            assert len({v[0] for v in row["votes"]}) == len(row["votes"])
            for peak, votes, a, b in row["votes"]:
                assert 1 <= votes <= 4 and 0 <= a <= 5 and 0 <= b <= 5
                if 2 in (a, b):
                    assert peak in {e[0] for e in r["opportunities"]}
    assert sum(f["selected"] for f in report["fits"]) == sum(
        v[1] for r in report["records"].values() for v in r["votes"]
    )
