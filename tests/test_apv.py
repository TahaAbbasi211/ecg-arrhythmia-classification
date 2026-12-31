"""Audit timing, feature isolation and matched independent outcomes."""

import json
import numpy as np
import pytest
from scripts.apv_cache import TARGETS, development
from scripts.apv_data import selection, verify, initial
from scripts.apv_report import calibration, sources, table, log, summarize, NATIVE, reserve
from scripts.apv_replay import targets, sources as replay_sources
from scripts.apv_stress import sources as stress_sources
from scripts.ibv_followup import FILE as LATER
from scripts.dro_report import read
from scripts.rsn_controls import SUBJECTS
from src.apv import ROUTES, FIELDS, policy
from src.apv_features import extract
from src.research import REPORT


def example(**kwargs):
    row = dict(
        usable=1,
        valid=True,
        margin=-0.1,
        supports=24,
        agreement=0.98,
        snr=60,
        noise=0.8,
        shape_v=0.99,
        slope_v=0.99,
        tail_v=0.97,
        shape_n=0.83,
        tail_n=0.70,
        call=1,
        amplitude=0.65,
        flanked=2,
        cycle=2.0,
        pause=1.0,
        delay_min=0.98,
        similar_n=0,
        peaks=720,
    )
    return {k: np.array([v]) for k, v in (row | kwargs).items()}


def decide(**kwargs):
    cfg = read("apv-frozen")
    grid = np.arange(1, 5) * 360, np.array([0, 1, 2, 3])
    return policy(grid, example(**kwargs), cfg)


def test_local_conflict_and_missing_descriptor():
    g, e = decide()
    assert e["route"][0] == 1
    np.testing.assert_equal(g["adaptive"][1], [0, 2, 2, 3])
    np.testing.assert_equal(g["agreement"][1], g["previous"][1])
    for margin in (-0.5, 0.5):
        _, out = decide(valid=False, margin=margin)
        assert out["score"][0] == pytest.approx(out["local_fit"][0] + out["reliability"][0] ** 2)
    for k, v in dict(
        agreement=0.75, supports=2, noise=6, usable=0, similar_n=4, call=2, snr=10, flanked=1
    ).items():
        grids, _ = decide(**{k: v})
        np.testing.assert_equal(grids["adaptive"][1], grids["previous"][1])
    np.testing.assert_equal(decide(ref36=0, ref54=2)[0]["adaptive"][1], g["adaptive"][1])
    with pytest.raises(ValueError):
        decide(peaks=99)


def test_adaptive_pause_and_opposite_polarity():
    g, e = decide(amplitude=2.5, call=2, pause=0.91, delay_min=0.7, agreement=0.5, margin=0.1)
    assert e["route"][0] == 0 and g["adaptive"][1][1] == 2 and g["fixed_pause"][1][1] == 1
    assert (
        decide(amplitude=2.5, call=2, pause=0.91, delay_min=0.9, agreement=0.5, margin=0.1)[0][
            "adaptive"
        ][1][1]
        == 1
    )
    g, e = decide(shape_n=-0.4, tail_n=-0.3, margin=0.15)
    assert e["route"][0] == 2 and g["adaptive"][1][1] == 2
    assert decide(shape_n=-0.4, tail_n=-0.3, margin=0.0)[0]["adaptive"][1][1] == 1


def test_query_exclusion_and_pause_repair():
    fs = 250
    q = np.arange(1, 121) * 360
    x = np.zeros(122 * fs)
    x[fs::fs] = 1.0
    calls = np.zeros(len(q), int)
    calls[::5] = 2
    index = 50
    q = np.insert(q, index + 1, q[index] + 72)
    calls = np.insert(calls, index + 1, 4)
    a = dict(
        q=q, call=calls, safe=np.ones(len(q), bool), jitter=np.zeros(len(q)), band1=np.full(len(q), 6.0)
    )
    d = extract(x, fs, a, q[[index]])
    # Of 24 V proposals, the first lacks a preceding beat and the query excludes itself.
    assert d["supports"][0] == 22
    assert d["pause"][0] == pytest.approx(1.0)
    assert d["lead_in"][0] == pytest.approx(1.0)
    calls[index] = 1
    other = extract(x, fs, a, q[[index]])
    for name in d:
        np.testing.assert_allclose(d[name], other[name])
    assert not extract(x, fs, a, q[[index]] + 8)["usable"].any()


def test_calibration_and_patient_isolation():
    cfg = read("apv-frozen")
    assert cfg["sources"] == calibration()
    assert tuple(cfg["routes"]) == ROUTES and tuple(cfg["design"]) == TARGETS
    for limit, r in zip(cfg["limits"], cfg["calibration"], strict=True):
        if r["controls"]:
            assert limit >= r["maximum"] + 0.02 - 1e-10
    data = selection()
    verify(data)
    other = json.loads(NATIVE.read_text())
    assert other == reserve()
    held = set(data["records"])
    later = set(other["records"])
    assert len(held) == 160 and len(later) == 24
    assert not held & later
    prior = set(development()) | set(read("ibv-transfer")["records"])
    for bank in ("lav-bank", "ibv-bank"):
        prior.update(read(bank)["patient"])
    assert not prior & (held | later)
    assert (
        len(
            {r["dat"] for r in data["records"].values()}
            | {r["hashes"]["dat"] for r in other["records"].values()}
        )
        == 184
    )


def test_event_reconciliation():
    report = read("apv-results")
    assert report["sources"] == sources()
    rows = report["records"]
    prior = development()
    native = read("ibv-transfer")["records"]
    counts = initial()["counts"]
    later = json.loads(LATER.read_text())
    assert set(rows["development"]) == set(prior)
    assert set(rows["native_development"]) == set(native)
    assert set(rows["native_fresh"]) == set(reserve()["records"])
    assert set(rows["fresh"]) == {k for k, r in selection()["yield"].items() if r["sparse"]}
    for split, group in rows.items():
        assert report["groups"][split] == json.loads(
            json.dumps(summarize(group), default=lambda x: x.tolist())
        )
        for k, r in group.items():
            assert len({e[0] for e in r["events"]}) == len(r["events"])
            for e in r["events"]:
                f = dict(zip(FIELDS, e[4:], strict=True))
                assert f["score"] > f["limit"]
                assert f["usable"] and f["supports"] >= 8
            for j, t in enumerate(("36", "54"), 2):
                before, after = r[t]["previous"], r[t]["adaptive"]
                cm = np.array(before["cm"])
                if split == "development":
                    assert before == prior[k][t]["adaptive"]
                elif split == "native_development":
                    assert before["cm"] == native[k][t]["adaptive"]
                else:
                    ref = (
                        counts[k]
                        if split == "fresh"
                        else later["counts"][later["records"][k]["segment"]]
                    )
                    for i, c in enumerate("NSV"):
                        assert cm[i].sum() == ref[c]
                assert sum(e[j] == "V" for e in r["opportunities"]) == cm[2, 1]
                delta = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
                delta[4] = 0
                cm[:, 1] -= delta
                cm[:, 2] += delta
                np.testing.assert_equal(cm, after["cm"])
                n = len(r["events"])
                np.testing.assert_equal(np.array(before["calls"]) + [-n, n], after["calls"])
    changed = {
        k: r["events"]
        for split in ("development", "native_development")
        for k, r in rows[split].items()
        if r["events"]
    }
    assert {k: len(v) for k, v in changed.items()} == {"p04608": 8, "p07908": 4, "p10432": 3}
    assert all(e[2:4] == ["V", "V"] for events in changed.values() for e in events)
    for name, render in (("patients", table), ("events", log)):
        assert render(rows) == (REPORT / f"apv-{name}.csv").read_text()


def test_held_out_outcomes():
    rows = read("apv-results")["records"]
    sparse = rows["fresh"]
    assert len(sparse) == 27 and sum(len(r["opportunities"]) for r in sparse.values()) == 1
    assert all(not r["events"] for r in sparse.values())
    native = rows["native_fresh"]
    assert sum(len(r["opportunities"]) for r in native.values()) == 93
    assert {k: len(r["events"]) for k, r in native.items() if r["events"]} == {
        "p08189": 1,
        "p00076": 1,
        "p09125": 2,
    }
    for r in native.values():
        assert all(e[2:4] == ["V", "V"] for e in r["events"])
        for t in ("36", "54"):
            before, after = r[t]["previous"]["cm"], r[t]["adaptive"]["cm"]
            for c in (0, 1, 3):
                assert before[c] == after[c]
            assert after[2][2] >= before[2][2]


def test_replay_and_controls():
    replay = read("apv-replay")
    assert replay["sources"] == replay_sources()
    assert set(replay["records"]) == set(targets()) | set(SUBJECTS) | set(TARGETS)
    rows = read("apv-results")["records"]
    for k in set(targets()) | set(TARGETS):
        r = next(g[k] for g in rows.values() if k in g)
        assert [e[0] for e in r["events"]] == replay["records"][k]["changes"]
    for k in SUBJECTS:
        for t in ("36", "54"):
            r = replay["records"][k][t]
            assert r["previous"] == r["adaptive"] == read("ibv-replay")["records"][k][t]["adaptive"]


def test_stress_outcomes():
    s = read("apv-stress")
    assert s["sources"] == stress_sources()
    assert s["changes"] == 15
    for r in s["trials"].values():
        assert sum(r["retained_by_patient"].values()) == r["retained"]
        for refs in r["references"].values():
            assert sum(refs) == r["retained"] + r["additional"]
    assert s["trials"]["agreement_+1"]["references"]["ref36"][0] == 1
    assert s["trials"]["delay_min_-1"]["references"]["ref36"][4] == 4
