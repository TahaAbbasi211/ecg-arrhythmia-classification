"""Patient splits, local episode boundaries, decision gating and report parity."""

import json
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.regime_data import selection, history, rank, FILE
from scripts.regime_report import groups, log, table, sources, verify
from scripts.regime_replay import TARGETS, sources as replay_sources
from scripts.regime_train import EXCLUDED, development, sources as training_sources
from scripts.regime_audit import sources as audit_sources, table as audit_table
from scripts.verify_assets import digest
from src.research import REPORT
from src.regime import regimes, features, CORE, SHAPE, decide, margin


def test_rate_and_dispersion():
    p = np.cumsum(np.repeat([300, 240, 240], 24))
    ep, reg = regimes(p)
    np.testing.assert_equal(ep, np.repeat([1, 2, 2], 24))
    assert not reg.any()
    p = np.cumsum(np.r_[np.full(24, 240), np.tile([200, 230, 260, 270], 6), np.tile([120, 300], 12)])
    ep, reg = regimes(p)
    np.testing.assert_equal(reg, np.repeat([0, 1, 2], 24))
    np.testing.assert_equal(ep, np.repeat([1, 2, 3], 24))
    np.testing.assert_equal(regimes(p * 2 + 400), (ep, reg))
    assert regimes(np.arange(121) * 240)[0][-1] == 2


@pytest.mark.parametrize("bad", [[3, 3], [4, 2], [1, np.nan], [[1, 2]]])
def test_invalid_timeline(bad):
    with pytest.raises(ValueError):
        regimes(np.array(bad))


def sample(n=6):
    p = np.arange(300) * 240
    ix = np.arange(30, 30 + n)
    d = {k: np.full(n, 0.7) for k in CORE + SHAPE}
    d.update(
        valid=np.ones(n, bool),
        protected=np.zeros(n, bool),
        coverage=np.full(n, 30),
        corr=np.full(n, 0.99),
        stability=np.full(n, 0.92),
    )
    for k in ("ms", "mv", "pv"):
        d[k] = np.zeros(n)
    return p, ix, d


@pytest.mark.parametrize("n", [0, 1, 12, 13, 60])
def test_episode_features(n):
    p, ix, d = sample(n)
    r = features(p, ix, d)
    assert r["x"].shape == (n, 63)
    assert np.isfinite(r["x"]).all()
    assert (r["route"] == (3 if n <= 12 else 0)).all()
    assert (abs(r["shift"]) <= 0.035).all() and r["eligible"].all()


def test_sparse_veto():
    p, ix, d = sample(8)
    d["stability"][:2] = 0.5
    d["nearby"][1] = 3
    d["protected"][2] = True
    d["mv"][3] = 0.7
    d["corr"][4] = 0.95
    d["future"][5] = 0
    d["scale"][6] = 2.6
    d["ms"][7] = 0.6
    a = features(p, ix, d)
    np.testing.assert_equal(np.flatnonzero(a["eligible"]), [1])


def test_threshold_and_peak_invariance():
    p, ix, d = sample()
    a = features(p, ix, d)
    base = np.full(len(p), 4)
    base[:4] = [0, 2, 3, 6]
    base[ix] = 1
    f = dict(limits=[0.5] * 6, model=dict(columns=a["columns"], trees=[], bias=0.0))
    a["shift"][:3] = [0.01, 0.0, -0.01]
    grids, details = decide((p, base), a, f)
    assert details["threshold"][0] < 0.5
    np.testing.assert_equal(grids["static"][1], base)
    np.testing.assert_equal(grids["adaptive"][0], p)
    np.testing.assert_equal(np.flatnonzero(grids["adaptive"][1] != base), [ix[0]])
    with pytest.raises(ValueError):
        decide((p, base), a, dict(f, limits=[0.1] * 6))
    with pytest.raises(ValueError):
        decide((p, base), a, dict(f, model=dict(f["model"], columns=[])))


def test_model_and_calibration():
    f = read("regime-frozen")
    assert f["sources"] == training_sources()
    assert f["previous"] == read("hvr-frozen")
    assert not set(f["fit"]) & set(f["validation"])
    assert set(f["model"]["patients"]) <= set(f["fit"])
    assert not set(f["fit"]) & set(read("hvr-results")["records"]["fresh"])
    assert EXCLUDED not in f["fit"] + f["validation"]
    assert EXCLUDED not in f["maxima"] and EXCLUDED not in f["unknown"]
    assert len(f["model"]["trees"]) == 80
    assert (np.array(f["limits"]) > np.max(list(f["maxima"].values()), axis=0)).all()
    assert np.all(np.array(f["strict"]) >= f["limits"])
    with pytest.raises(ValueError):
        margin(np.zeros((1, 62)), f["model"])


def test_independent_mixed_split():
    manifest = selection()
    prior = history()
    verify(manifest, prior)
    assert len(manifest["records"]) == 168
    assert rank(manifest["counts"]) == manifest["arms"]
    with pytest.raises(ValueError):
        rank({})
    with pytest.raises(ValueError):
        verify(manifest, prior | manifest["records"])
    for k, v in manifest["yield"].items():
        assert manifest["counts"][k]["S"] > 0 and manifest["counts"][k]["N"] >= 100
        assert v["sparse"] == (v["raw"] * 60 * v["fs"] < v["samples"] * 10)


def test_metrics_and_timelines():
    report = read("regime-results")
    records = report["records"]
    manifest = selection()
    old = development()
    assert report["sources"] == sources() | {FILE.as_posix(): digest(FILE)}
    assert set(records["development"]) == set(old)
    assert set(records["fresh"]) == {k for k, r in manifest["yield"].items() if r["sparse"]}
    assert report["groups"] == json.loads(
        json.dumps(groups(records, manifest["arms"]), default=lambda x: x.tolist())
    )
    assert table(records) == (REPORT / "regime-patients.csv").read_text()
    assert log(records) == (REPORT / "regime-events.csv").read_text()
    for role, rows in records.items():
        for k, r in rows.items():
            assert (
                len({e[0] for e in r["events"]}) == len(r["events"]) <= r["eligible"] <= r["candidates"]
            )
            for j, t in enumerate(("36", "54"), 1):
                a = r[t]
                prev = np.array(a["previous"]["cm"])
                if role == "development":
                    assert old[k][t]["adaptive"] == a["previous"]
                else:
                    assert prev[1].sum() == manifest["counts"][k]["S"]
                    assert prev[0].sum() == manifest["counts"][k]["N"]
                for row in a.values():
                    now = np.asarray(row["cm"])
                    np.testing.assert_equal(prev[:, 2:], now[:, 2:])
                    np.testing.assert_equal(prev.sum(1), now.sum(1))
                    assert (now[:, 1] <= prev[:, 1]).all()
                diff = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
                diff[4] = 0
                after = np.array(a["adaptive"]["cm"])
                np.testing.assert_equal(prev[:, 1] - after[:, 1], diff)
                np.testing.assert_equal(after[:, 0] - prev[:, 0], diff)
                assert a["previous"]["calls"][0] - a["adaptive"]["calls"][0] == len(r["events"])
                if role == "development" and k != EXCLUDED:
                    assert not diff[1:].any()


def test_rematch():
    report = read("regime-results")["records"]
    a = read("regime-audit")
    assert a["sources"] == audit_sources()
    assert audit_table(a["records"]) == (REPORT / "regime-audit.csv").read_text()
    for role, rows in report.items():
        checked = a["records"][role]
        assert set(checked) == {k for k, r in rows.items() if role == "fresh" or r["eligible"]}
        for k, r in checked.items():
            for j, t in enumerate(("36", "54"), 1):
                row = rows[k]
                assert sum(r[t]["eligible"]) == row["eligible"]
                assert sum(r[t]["all"]) == row["candidates"]
                counts = np.bincount(["NSVFQU".index(e[j]) for e in row["events"]], minlength=6)
                np.testing.assert_equal(r[t]["switched"], counts)
                assert (r[t]["conservative"] <= counts).all()
                assert (r[t]["strict_unknown"] <= counts).all()


def test_raw_replay():
    report = read("regime-replay")
    old = read("hvr-replay")["records"]
    records = read("regime-guard-results")["records"]
    dev = records["development"] | records["replication"]
    assert report["sources"] == replay_sources()
    assert set(report["records"]) == set(TARGETS) | {k for k in old if k.startswith("I")}
    for k, r in report["records"].items():
        if k in TARGETS:
            assert r["changes"] == len(dev[k]["events"]) < r["peaks"]
            assert r["review"] == len(dev[k]["review"])
        else:
            for t in ("36", "54"):
                assert r[t]["previous"] == old[k][t]["adaptive"]
                assert r[t]["adaptive"] == r[t]["previous"]
