"""Audit timing, feature isolation and matched independent outcomes."""

import json
import numpy as np
import pytest
from scripts.bcm_cache import TARGETS, development
from scripts.bcm_data import selection, verify, initial
from scripts.bcm_report import calibration, sources, table, log, summarize, NATIVE, reserve
from scripts.bcm_replay import targets, sources as replay_sources
from scripts.bcm_stress import sources as stress_sources
from scripts.ibv_followup import FILE as LATER
from scripts.dro_report import read
from scripts.rsn_controls import SUBJECTS
from src.bcm import ROUTES, FIELDS, policy
from src.bcm_features import extract
from src.research import REPORT


def test_context_excludes_queries_and_handles_missing_support():
    q = np.arange(1, 151) * 360
    calls = np.zeros(len(q), int)
    calls[::6] = 2
    samples = np.zeros(152 * 250)
    samples[250::250] = 1.0
    samples[(q[calls == 2] / 360 * 250).astype(int)] = -1.0
    peaks = q[[18, 42, 90]]
    a = extract(samples, 250, q, calls, peaks)
    assert (a["context_ok"] == 1).all()
    assert (a["v_seeds"] == 21).all()
    calls[[18, 42, 90]] = 0
    b = extract(samples, 250, q, calls, peaks)
    for k in a:
        np.testing.assert_allclose(a[k], b[k])
    assert not extract(samples, 250, q, calls, peaks + 8)["context_ok"].any()
    assert not extract(samples, 250, q, calls * 0, peaks)["context_ok"].any()
    with pytest.raises(ValueError):
        extract(samples, 250, q[::-1], calls, peaks)


def test_routes_abstention_and_timeline():
    cfg = read("bcm-frozen")
    p = np.arange(1, 8) * 360
    labels = np.array([0, 1, 1, 1, 1, 2, 3])
    d = dict(
        peaks=p[labels == 1],
        context_ok=np.ones(4),
        usable=np.ones(4),
        valid=np.ones(4, bool),
        snr=np.full(4, 20),
        normal_pair=np.full(4, 2),
        support_v=np.ones(4),
        support_n=np.array([0, 0, 0, 1]),
        v_seeds=np.full(4, 10),
        level=np.array([1.0, 1.0, 2.0, 1.0]),
        margin=np.full(4, 0.2),
        call=np.array([1, 1, 2, 1]),
        shape_gap=np.array([0.0, 0.3, 0.3, 0.0]),
        width_ratio=np.full(4, 0.9),
        coupling_ratio=np.full(4, 0.4),
        pause_ratio=np.full(4, 1.5),
        instability=np.full(4, 0.1),
        **{
            k: np.ones(4)
            for k in ("rhythm", "morphology", "context", "prev_fit", "next_fit", "recovery_v")
        },
    )
    out, info = policy((p, labels), d, cfg)
    np.testing.assert_equal(info["route"][:3], [0, 1, 2])
    np.testing.assert_equal(out["adaptive"][1], [0, 2, 2, 2, 1, 2, 3])
    np.testing.assert_equal(out["previous"][1], [0, 1, 1, 1, 1, 2, 3])
    for key in ("context_ok", "v_seeds", "normal_pair", "usable"):
        out, _ = policy((p, labels), dict(d, **{key: np.zeros(4)}), cfg)
        np.testing.assert_equal(out["adaptive"][1], labels)
    with pytest.raises(ValueError):
        policy((p + 1, labels), d, cfg)
    with pytest.raises(ValueError):
        policy((p, labels), d, dict(cfg, limits=[1, 2, np.nan]))


def test_development_sensitivity():
    report = read("bcm-stress")
    assert report["sources"] == stress_sources()
    assert report["changes"] == 61
    for r in report["trials"].values():
        assert sum(r["retained_by_patient"].values()) == r["retained"]
        for refs in r["references"].values():
            assert sum(refs) == r["retained"] + r["additional"]
    assert report["trials"]["level_+1"]["references"]["ref36"][1] == 4


def test_calibration_and_patient_isolation():
    cfg = read("bcm-frozen")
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
    assert len(held) == 160 and len(later) == 36
    assert not held & later
    a, b = development()
    prior = set(a) | set(b)
    for bank in ("lav-bank", "ibv-bank"):
        prior.update(read(bank)["patient"])
    assert not prior & (held | later)
    assert (
        len(
            {r["dat"] for r in data["records"].values()}
            | {r["hashes"]["dat"] for r in other["records"].values()}
        )
        == 196
    )


def test_event_reconciliation():
    report = read("bcm-results")
    assert report["sources"] == sources()
    rows = report["records"]
    prior, native = development()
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
                assert f["context_ok"] and f["v_seeds"] >= 10
            for j, t in enumerate(("36", "54"), 2):
                before, after = r[t]["previous"], r[t]["adaptive"]
                cm = np.array(before["cm"])
                if split == "development":
                    assert before == prior[k][t]["adaptive"]
                elif split == "native_development":
                    assert before == native[k][t]["adaptive"]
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
    assert all(e[2:4] == ["V", "V"] for events in changed.values() for e in events)
    assert {k: len(v) for k, v in changed.items()} == dict(zip(TARGETS, [43, 10, 8], strict=True))
    for name, render in (("patients", table), ("events", log)):
        assert render(rows) == (REPORT / f"bcm-{name}.csv").read_text()


def test_independent_changes_are_confirmed_and_preserve_other_classes():
    rows = read("bcm-results")["records"]
    changed = []
    for split in ("fresh", "native_fresh"):
        for k, r in rows[split].items():
            changed.extend((k, e[:4]) for e in r["events"])
            for t in ("36", "54"):
                before = np.asarray(r[t]["previous"]["cm"])
                after = np.asarray(r[t]["adaptive"]["cm"])
                np.testing.assert_equal(before[[0, 1, 3, 4, 5]], after[[0, 1, 3, 4, 5]])
                assert after[2, 2] - before[2, 2] == len(r["events"])
    assert changed == [("p07897", [12083, "ambiguous", "V", "V"])]


def test_replay_and_controls():
    replay = read("bcm-replay")
    assert replay["sources"] == replay_sources()
    assert set(replay["records"]) == set(targets()) | set(SUBJECTS) | set(TARGETS)
    rows = read("bcm-results")["records"]
    for k in set(targets()) | set(TARGETS):
        r = next(g[k] for g in rows.values() if k in g)
        assert [e[0] for e in r["events"]] == replay["records"][k]["changes"]
    for k in SUBJECTS:
        for t in ("36", "54"):
            r = replay["records"][k][t]
            assert r["previous"] == r["adaptive"] == read("apv-replay")["records"][k][t]["adaptive"]
