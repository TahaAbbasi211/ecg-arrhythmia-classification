"""Verify adaptive fusion, donor isolation and complete accounting of S-to-V changes."""

import json
import numpy as np
import pytest
from scripts.mcg_cache import TARGET, development
from scripts.mcg_data import selection, verify, initial
from scripts.mcg_report import calibration, sources, table, log, summarize
from scripts.mcg_train import balanced
from scripts.mcg_replay import targets, sources as replay_sources
from scripts.mcg_stress import sources as stress_sources
from scripts.dro_report import read
from scripts.rsn_controls import SUBJECTS
from src.mcg import ROUTES, FIELDS, policy
from src.research import REPORT


def example(n=8):
    d = {
        k: np.full(n, v)
        for k, v in dict(
            safe=True,
            l=0.68,
            r=1.31,
            relative=1.6,
            snr=20.0,
            band1=8.0,
            jitter=0.02,
            displacement=0.004,
            consensus=0.99,
            scatter=0.01,
            v_match=0.98,
            anchors=300,
            amplitude=1.6,
            ratio_z=6.0,
            support=16,
            local_fit=0.96,
            fraction=0.18,
            normal_fit=0.95,
            derivative=0.9,
            contrast=-0.2,
            width=1.2,
            pcorr=0.1,
        ).items()
    }
    d["shape"] = np.tile(np.sin(np.arange(32)), (n, 1))
    return d


def test_query_exclusion_and_sparse_support():
    frozen = read("mcg-frozen")
    d = example()
    grid = np.arange(8) * 36000, np.ones(8, int)
    grids, e = policy(grid, d, frozen)
    np.testing.assert_equal(e["neighbors"], 7)
    np.testing.assert_allclose(e["floor"], 0.12, atol=1e-8)
    np.testing.assert_equal(grids["adaptive"][1], 2)
    np.testing.assert_equal(grids["fixed_gate"][1], 1)
    np.testing.assert_equal(grid[1], 1)
    x = example(2)
    outputs, e = policy((grid[0][:2], grid[1][:2]), x, frozen)
    np.testing.assert_equal(outputs["adaptive"][1], 1)
    np.testing.assert_equal(e["neighbors"], 0)
    np.testing.assert_equal(e["floor"], 0.35)


def test_no_quality_override_or_label_dependence():
    frozen = read("mcg-frozen")
    grid = np.arange(11) * 36000, np.array([0, 2, 3] + [1] * 8)
    d = example()
    d["v_match"][0] = 0.94
    d["safe"][1] = False
    d["shape"][2] *= -1
    grids, e = policy(grid, d, frozen)
    np.testing.assert_equal(grids["adaptive"][1][:6], grid[1][:6])
    assert not e["eligible"][:3].any()
    extra = policy(grid, dict(d, ref36=np.zeros(8), ref54=np.ones(8)), frozen)[0]
    np.testing.assert_equal(grids["adaptive"][1], extra["adaptive"][1])
    with pytest.raises(ValueError):
        policy(grid, example(3), frozen)
    with pytest.raises(ValueError):
        policy((grid[0][::-1], grid[1]), d, frozen)
    with pytest.raises(ValueError):
        policy(grid, d, dict(frozen, routes=ROUTES[::-1]))


def test_patient_balance_and_calibration():
    y = np.array([0, 0, 0, 1, 1, 1])
    g = np.array(["a", "a", "b", "a", "b", "b"])
    w = balanced(y, g)
    for k in ("a", "b"):
        for cls in (0, 1):
            assert w[(g == k) & (y == cls)].sum() == pytest.approx(12.5)
    with pytest.raises(ValueError):
        balanced(y[:3], g[:3])
    frozen = read("mcg-frozen")
    assert frozen["sources"] == calibration()
    assert frozen["excluded"] == TARGET
    assert frozen["training_counts"] == [334, 9]
    assert frozen["positive_patients"] == 5
    assert frozen["refit"]["unsafe"] == 0 and frozen["refit"]["changes"] == 5
    data = selection()
    verify(data)
    assert len(data["records"]) == 160
    with pytest.raises(ValueError):
        verify(dict(data, **{"yield": {}}))
    assert not ({TARGET} | set(data["records"])) & set(read("lav-bank")["patient"])


def test_event_reconciliation():
    report = read("mcg-results")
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
                assert 0.12 - 1e-9 <= f["floor"] <= 0.35
                assert f["fraction"] > f["floor"] and f["v_match"] > 0.95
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
    assert len(dev[TARGET]["events"]) == 7
    assert all(e[2:4] == ["V", "V"] for r in dev.values() for e in r["events"])
    assert sum(len(r["events"]) for r in dev.values()) == 12
    assert dev[TARGET]["36"]["fixed_gate"] == dev[TARGET]["36"]["previous"]
    for name, render in (("patients", table), ("events", log)):
        assert render(rows) == (REPORT / f"mcg-{name}.csv").read_text()


def test_frozen_independent_outcome():
    rows = read("mcg-results")["records"]["fresh"]
    assert len(rows) == 22
    assert sum(r["candidates"] for r in rows.values()) == 50
    assert sum(len(r["opportunities"]) for r in rows.values()) == 1
    for r in rows.values():
        assert not r["events"] and r["eligible"] == 0
        for t in ("36", "54"):
            assert r[t]["previous"] == r[t]["adaptive"]


def test_raw_replay_and_controls():
    replay = read("mcg-replay")
    assert replay["sources"] == replay_sources()
    assert set(replay["records"]) == set(targets()) | set(SUBJECTS)
    rows = read("mcg-results")["records"]
    for k in targets():
        r = next(group[k] for group in rows.values() if k in group)
        assert [e[0] for e in r["events"]] == replay["records"][k]["changes"]
    for k in SUBJECTS:
        for t in ("36", "54"):
            r = replay["records"][k][t]
            assert r["previous"] == r["adaptive"] == read("arf-replay")["records"][k][t]["adaptive"]


def test_peer_removal_accounting():
    stress = read("mcg-stress")
    assert stress["sources"] == stress_sources()
    dev = read("mcg-results")["records"]["development"]
    assert set(stress["records"]) == {k for k, r in dev.items() if r["events"]}
    for k, row in stress["records"].items():
        assert row["calls"] == dev[k]["candidates"]
        assert row["opportunities"] == row["calls"] - 1
        assert row["changed"] == [e[0] for e in dev[k]["events"]]
        assert len(row["retained"]) == len(row["changed"])
        assert all(0 <= c <= row["opportunities"] for c in row["retained"])
        assert not row["additional"]
    assert stress["records"][TARGET]["retained"] == [7] * 7
