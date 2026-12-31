"""Audit query isolation, replay and both reference matching tolerances."""

import json
import numpy as np
import pytest
from scripts.ibv_cache import TARGETS, development
from scripts.ibv_followup import (
    FILE as FOLLOWUP,
    name as segment_name,
    prior,
    sources as followup_sources,
)
from scripts.ibv_data import selection, verify, initial
from scripts.ibv_report import calibration, sources, table, log, summarize
from scripts.ibv_replay import targets, sources as replay_sources
from scripts.ibv_stress import sources as stress_sources, deletion_margins
from scripts.ibv_transfer import selection as transfer, sources as transfer_sources
from scripts.dro_report import read
from scripts.rsn_controls import SUBJECTS
from src.ibv import ROUTES, FIELDS, policy
from src.ibv_features import nearest, extract
from src.ibv_retrieval import descriptor, retrieve
from src.research import REPORT


def example():
    return {
        k: np.array([v])
        for k, v in dict(
            valid=True,
            band=6.0,
            jitter=0.01,
            pre=0.45,
            post=1.0,
            offset=1,
            call=1,
            height=1.0,
            wide=0.97,
            v_wide=0.88,
            v_short=0.9,
            v_slope=0.91,
            coupling=20,
            peers=22,
            broad=1.0,
            repeat=0,
            local=0,
            left=0.61,
            right=1.4,
            regular=0.03,
            margin=-0.2,
            normal=0.97,
            slope=0.93,
        ).items()
    } | {"shape": np.zeros((1, 48))}


def test_isolated_route():
    f = read("ibv-frozen")
    d = example()
    grid = np.arange(4) * 300, np.array([0, 1, 2, 3])
    g, e = policy(grid, d, f)
    assert e["route"][0] == 2
    np.testing.assert_equal(g["adaptive"][1], [0, 2, 2, 3])
    for name in ("previous", "agreement", "exact_time"):
        np.testing.assert_equal(g[name][1], [0, 1, 2, 3])
    for k, v in dict(
        repeat=1,
        local=1,
        coupling=1,
        regular=0.2,
        v_slope=0.5,
        v_short=0.4,
        v_wide=0.6,
        valid=False,
        margin=-1.0,
    ).items():
        out, _ = policy(grid, dict(d, **{k: np.array([v])}), f)
        np.testing.assert_equal(out["adaptive"][1], grid[1])
    out, _ = policy(grid, dict(d, ref36=np.zeros(1), ref54=np.ones(1)), f)
    np.testing.assert_equal(out["adaptive"][1], g["adaptive"][1])
    with pytest.raises(ValueError):
        policy(grid, dict(d, peaks=np.array([20])), f)
    with pytest.raises(ValueError):
        policy(grid, d, dict(f, routes=ROUTES[::-1]))


def test_displaced_and_recurrent():
    f = read("ibv-frozen")
    d = example()
    grid = (np.array([500]), np.array([1]))
    for call, want in [(2, 0), (1, 1)]:
        row = dict(
            d,
            **{
                k: np.array([v])
                for k, v in dict(
                    call=call,
                    height=2,
                    wide=0.65,
                    v_wide=0.99,
                    v_short=0.99,
                    v_slope=0.99,
                    broad=0.72,
                    margin=0.1,
                    repeat=2,
                ).items()
            },
        )
        g, e = policy(grid, row, f)
        assert e["route"][0] == want and g["adaptive"][1][0] == 2
        g, _ = policy(grid, dict(row, margin=np.array([0.0])), f)
        assert g["adaptive"][1][0] == 1
        g, _ = policy(grid, dict(row, band=np.array([1.0])), f)
        assert g["adaptive"][1][0] == 1


def test_temporal_alignment():
    q = np.arange(1, 81) * 360
    # An exact midpoint goes to the later proposal. The distance veto still applies.
    np.testing.assert_equal(nearest(q, np.array([100, 361, 719, 900, 30000])), [0, 0, 1, 2, 79])
    with pytest.raises(ValueError):
        nearest(q[::-1], q)
    a = dict(
        q=q,
        safe=np.ones(80, bool),
        call=np.zeros(80, int),
        pre=np.ones(80),
        band1=np.full(80, 8.0),
        jitter=np.zeros(80),
    )
    x = np.zeros(82 * 250)
    x[250::250] = 1.0
    d = extract(x, 250, a, q[30:33] + np.array([0, 7, 8]))
    np.testing.assert_equal(d["valid"], [True, True, False])
    np.testing.assert_allclose(d["shape"][0], d["shape"][1], atol=1e-6)


def test_donor_exclusion_and_deletion_equivalence():
    d = dict(example(), patient=np.array(["p0"]))
    x = descriptor(d)[0]
    person = np.repeat([f"p{i}" for i in range(7)], 6)
    y = np.tile(np.repeat([0, 1, 2], 2), 7)
    bank = dict(patient=person, label=y, x=np.tile(x, (len(y), 1)))
    bank["x"][:, 0] += np.repeat(np.arange(7), 6) * (1 + y)
    actual = retrieve(d, d["patient"], bank)
    assert actual["dist_n"][0] == pytest.approx(2.5)
    owners, m = deletion_margins(d, bank)
    for i, k in enumerate(owners):
        after = retrieve(d, d["patient"], {n: a[person != k] for n, a in bank.items()})
        np.testing.assert_allclose(m[:, i], after["margin"])


def test_frozen_sources_and_split():
    f = read("ibv-frozen")
    assert f["sources"] == calibration()
    assert tuple(f["excluded"]) == TARGETS
    data = selection()
    verify(data)
    assert len(data["records"]) == 160
    with pytest.raises(ValueError):
        verify(dict(data, **{"yield": {}}))
    archive = read("ibv-bank")
    assert not (set(TARGETS) | set(data["records"])) & set(archive["patient"])
    assert len(set(archive["patient"])) == 310
    assert len(archive["x"]) == len(archive["patient"]) == len(archive["label"])
    assert not set(data["records"]) & set(read("lav-bank")["patient"])


def test_event_reconciliation():
    report = read("ibv-results")
    assert report["sources"] == sources()
    rows = report["records"]
    prior = development()
    counts = initial()["counts"]
    assert set(rows["development"]) == set(prior)
    assert set(rows["fresh"]) == {k for k, r in selection()["yield"].items() if r["sparse"]}
    for split, group in rows.items():
        assert report["groups"][split] == json.loads(
            json.dumps(summarize(group), default=lambda x: x.tolist())
        )
        for k, r in group.items():
            assert len({e[0] for e in r["events"]}) == len(r["events"])
            for e in r["events"]:
                f = dict(zip(FIELDS, e[4:], strict=True))
                assert f["offset"] <= 7
                assert f["score"] > f["limit"]
            for j, t in enumerate(("36", "54"), 2):
                before, after = r[t]["previous"], r[t]["adaptive"]
                if split == "development":
                    assert before == prior[k][t]["adaptive"]
                else:
                    for i, c in enumerate("NSV"):
                        assert sum(before["cm"][i]) == counts[k][c]
                cm = np.array(before["cm"])
                assert sum(e[j] == "V" for e in r["opportunities"]) == cm[2, 1]
                changes = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
                changes[4] = 0
                cm[:, 1] -= changes
                cm[:, 2] += changes
                np.testing.assert_equal(cm, after["cm"])
                n = len(r["events"])
                np.testing.assert_equal(np.array(before["calls"]) + [-n, n], after["calls"])
    dev = rows["development"]
    assert [len(dev[k]["events"]) for k in TARGETS] == [18, 1]
    assert all(e[2:4] == ["V", "V"] for r in dev.values() for e in r["events"])
    assert sum(len(r["events"]) for r in dev.values()) == 27
    assert dev[TARGETS[0]]["36"]["exact_time"] == dev[TARGETS[0]]["36"]["previous"]
    assert dev[TARGETS[1]]["36"]["agreement"] == dev[TARGETS[1]]["36"]["previous"]
    for name, render in (("patients", table), ("events", log)):
        assert render(rows) == (REPORT / f"ibv-{name}.csv").read_text()


def test_raw_replay_and_controls():
    replay = read("ibv-replay")
    assert replay["sources"] == replay_sources()
    assert set(replay["records"]) == set(targets()) | set(SUBJECTS)
    rows = read("ibv-results")["records"]
    for k in targets():
        r = next(group[k] for group in rows.values() if k in group)
        assert [e[0] for e in r["events"]] == replay["records"][k]["changes"]
    for k in SUBJECTS:
        for t in ("36", "54"):
            r = replay["records"][k][t]
            assert r["previous"] == r["adaptive"] == read("mcg-replay")["records"][k][t]["adaptive"]


def test_stress_outcomes():
    stress = read("ibv-stress")
    assert stress["sources"] == stress_sources()
    assert stress["donors"] == 310
    rows = stress["records"]
    assert sum(r["changed"] for r in rows) == 27
    assert all(r["hits"] == 310 for r in rows if r["changed"] and r["patient"] in TARGETS)
    assert all(r["ref36"] in (2, 4) and r["ref54"] in (2, 4) for r in rows if r["hits"])
    assert stress["shorter_pause_extra"]["ref36"] == [0, 0, 8, 0, 5, 0]


def test_independent_screen():
    rows = read("ibv-results")["records"]["fresh"]
    assert len(rows) == 23 and sum(r["candidates"] for r in rows.values()) == 74
    for r in rows.values():
        assert not r["opportunities"] and not r["events"]
        for t in ("36", "54"):
            assert r[t]["previous"] == r[t]["adaptive"]


def test_followup_segments():
    data = json.loads(FOLLOWUP.read_text())
    report = read("ibv-followup")
    assert report["sources"] == followup_sources()
    pool = selection()["records"]
    assert set(data["records"]) == set(data["yield"]) <= set(pool)
    seen = {r["dat"] for r in (prior() | pool).values()}
    for k, r in data["records"].items():
        assert r["segment"] in [segment_name(k, i) for i in range(1, 5)]
        assert r["hashes"]["dat"] not in seen
        seen.add(r["hashes"]["dat"])
        info = data["yield"][k]
        assert info["sparse"] == (info["raw"] * 60 * info["fs"] < info["samples"] * 10)
    assert set(report["records"]) == {k for k, r in data["yield"].items() if r["sparse"]}
    reconcile_segments(data, report)


def test_native_transfer():
    data = json.loads(FOLLOWUP.read_text())
    report = read("ibv-transfer")
    assert report["sources"] == transfer_sources()
    assert len(report["records"]) == 12
    assert set(report["records"]) == set(transfer())
    assert all(not data["yield"][k]["sparse"] for k in report["records"])
    reconcile_segments(data, report)
    events = [(k, e) for k, r in report["records"].items() for e in r["events"]]
    assert sum(e["reference"] == [2, 2] for _, e in events) == 14
    assert sorted((k, e["reference"]) for k, e in events if e["changed"]) == [
        ("p01773", [4, 4]),
        ("p10432", [2, 2]),
        ("p10432", [2, 2]),
    ]


def reconcile_segments(data, report):
    for k, r in report["records"].items():
        counts = data["counts"][data["records"][k]["segment"]]
        for j, t in enumerate(("36", "54")):
            cm = np.array(r[t]["previous"])
            for i, c in enumerate("NSV"):
                assert cm[i].sum() == counts[c]
            assert cm[2, 1] == sum(e["reference"][j] == 2 for e in r["events"])
            for e in r["events"]:
                c = e["reference"][j]
                if e["changed"] and c != 4:
                    cm[c, 1] -= 1
                    cm[c, 2] += 1
            np.testing.assert_equal(cm, r[t]["adaptive"])
