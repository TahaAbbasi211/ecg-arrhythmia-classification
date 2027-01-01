"""Audit prototype retrieval, disjoint calibration, native decisions and waveform replays."""

import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import pytest
from scripts.cmr_freeze import sources, split, fit
from scripts.cmr_report import summary, table, read, TARGETS
from scripts.verify_assets import digest
from src.cmr import blend, scores, policy, ROUTES, FIELDS
from src.cmr_features import retrieve, EXTRA
from src.research import REPORT


def signal():
    p = 360 * np.arange(1, 91)
    pred = np.zeros(len(p), int)
    pred[::5] = 2
    pred[41] = 1
    t = np.arange(92 * 250)
    x = np.zeros(len(t))
    for j, c in zip(p, pred, strict=True):
        x += np.exp(-(((t - j * 250 / 360) / (4 if c == 0 else 8)) ** 2))
    return x, p, pred


def test_query_excluded_and_templates_gain_invariant():
    x, p, pred = signal()
    a, ok = retrieve(x, 250, p, pred)
    b, valid = retrieve(-2 * x, 250, p, pred)
    assert valid.all() and ok.all()
    np.testing.assert_allclose(a, b, atol=1e-8)
    d = dict(zip(EXTRA, a[0], strict=True))
    assert d["v_fit"] > d["n_fit"]
    assert d["v_support"] == 9 and d["peer_support"] == 0
    pred[51] = 1
    result, _ = retrieve(x, 250, p, pred)
    assert (result[:, EXTRA.index("peer_support")] == 1).all()


def test_no_ventricular_support_and_invalid_waveforms():
    x, p, pred = signal()
    pred[pred == 2] = 0
    a, _ = retrieve(x, 250, p, pred)
    assert a[0, EXTRA.index("v_support")] == 0
    assert not retrieve(x * 0, 250, p, pred)[1].any()
    x[0] = np.nan
    assert not retrieve(x, 250, p, pred)[1].any()
    with pytest.raises(ValueError):
        retrieve(x, 250, p[::-1], pred)


def test_soft_minimum_and_continuity_across_old_limits():
    z = blend(np.arange(4.0), np.ones(4))
    assert (np.diff(z) > 0).all()
    for cut in (0.9, 0.925):
        x = np.ones((2, len(FIELDS)))
        x[:, FIELDS.index("qrs")] = [cut - 1e-6, cut + 1e-6]
        x[:, FIELDS.index("coupling")] = 0.68
        x[:, FIELDS.index("noise")] = 0.003
        ok, raw, u = scores(x, np.ones(2, bool))
        assert ok.all() and u.min() > 0
        np.testing.assert_allclose(raw[0], raw[1], atol=1e-4)


def test_no_candidates_or_bad_timelines():
    p = np.arange(5)
    pred = np.array([0, 2, 3, 6, 0])
    cfg = read("cmr-frozen")
    (_, out), info = policy((p, pred), p[:0], np.empty((0, len(FIELDS))), np.zeros(0, bool), cfg)
    assert not info["active"].any()
    np.testing.assert_equal(out, pred)
    with pytest.raises(ValueError, match="timeline"):
        policy((p, pred), p[:1], np.empty((1, len(FIELDS))), np.ones(1, bool), cfg)


def test_reject_invalid_calibration_and_nonfinite_data():
    p = np.arange(4)
    pred = np.array([0, 1, 2, 3])
    x = np.full((1, len(FIELDS)), np.nan)
    cfg = read("cmr-frozen")
    args = ((p, pred), p[1:2], x, np.ones(1, bool))
    (_, out), info = policy(*args, cfg)
    assert not info["eligible"].any()
    np.testing.assert_equal(out, pred)
    for broken in (
        dict(knots=[0, 0], values=[0, 1]),
        dict(values=[2]),
        dict(limits=[np.inf] * 4),
        dict(routes=[]),
    ):
        with pytest.raises(ValueError, match="calibration"):
            policy(*args, dict(cfg, **broken))


def test_patient_weighted_isotonic_calibration():
    z = np.repeat(np.array([-0.5, 0.2, 0.3, 0.2, 0.8])[:, None], len(ROUTES), axis=1)
    y = np.array([False, True, True, False, True])
    keys = np.array(list("aabbc"))
    first = fit(z, y, keys)
    ix = [0, 1, 2, 3, 4, 0, 1]
    second = fit(z[ix], y[ix], keys[ix])
    for n in ("limits", "knots", "values"):
        np.testing.assert_allclose(first[n], second[n])
    assert (np.diff(first["values"]) >= 0).all()
    with pytest.raises(ValueError):
        fit(z, y | True, keys)


@pytest.fixture(scope="module")
def result():
    return read("cmr-results")


def test_patient_disjoint_freeze_and_diagnostics(result):
    cfg = read("cmr-frozen")
    assert cfg["sources"] == sources()
    old, fresh = split()
    assert len(old) == 374 and len(fresh) == 64 and old.keys().isdisjoint(fresh)
    assert set(TARGETS) <= old.keys()
    assert result["records"]["held"].keys() == fresh.keys()
    assert result["records"]["development"].keys() == old.keys()
    patients = [k for fold in cfg["folds"] for k in fold["patients"]]
    assert set(patients) <= old.keys() and len(set(patients)) == len(patients)
    assert sum(f["eligible"] for f in cfg["folds"]) == cfg["eligible"]
    diagnostic = read("cmr-diagnostics")
    for record in (result, diagnostic):
        for path, h in record["sources"].items():
            assert digest(Path(path)) == h
    for fold, report in zip(cfg["folds"], diagnostic["calibration"], strict=True):
        events = report["events"]
        assert all(e["patient"] in fold["patients"] for e in events)
        assert sum(e["refs"] == "VV" for e in events) == fold["recovered"]
        assert sum(e["refs"] != "VV" for e in events) == fold["other"]


def test_native_ledger_and_matrices(result):
    with (REPORT / "cmr-events.csv").open(newline="") as stream:
        calls = defaultdict(list)
        for e in csv.DictReader(stream):
            calls[e["patient"]].append(e)
            assert e["patient"] in result["records"][e["sample"]]
            active = (
                bool(int(e["eligible"])) and float(e["margin"]) > 0 and float(e["confidence"]) >= 0.90
            )
            assert active == bool(int(e["changed"]))
    for name, group in result["records"].items():
        observed, expected = summary(group), result["groups"][name].copy()
        assert observed.pop("brier") == pytest.approx(expected.pop("brier"), abs=1e-14)
        np.testing.assert_equal(observed, expected)
        for k, r in group.items():
            events = calls[k]
            assert len(events) == r["candidates"]
            assert sum(int(e["eligible"]) for e in events) == r["eligible"]
            retained = [e for e in events if int(e["changed"])]
            assert [int(e["peak_360hz"]) for e in retained] == r["changes"]
            for t, ms in (("36", 100), ("54", 150)):
                before = np.array(r[t]["previous"]["cm"])
                after = np.array(r[t]["adaptive"]["cm"])
                delta = np.bincount(
                    ["NSVFQU".index(e[f"reference_{ms}ms"]) for e in retained], minlength=6
                )
                np.testing.assert_equal(delta, r["audit" + t]["accepted"])
                assert before[2, 1] == r["audit" + t]["missed"]
                delta[4] = 0
                before[:, 1] -= delta
                before[:, 2] += delta
                np.testing.assert_equal(before, after)
    assert table(result["records"]) == (REPORT / "cmr-patients.csv").read_text()


@pytest.mark.parametrize("role,suffix", [("development", ""), ("held", "-held")])
def test_waveform_replay(role, suffix, result):
    replay = read("cmr-replay" + suffix)
    for path, h in replay["sources"].items():
        assert digest(Path(path)) == h
    group = result["records"][role]
    expected = (
        set(TARGETS)
        if not suffix
        else {k for k, r in group.items() if r["changes"] or r["audit36"]["missed"]}
    )
    assert set(replay["records"]) == expected
    for k, r in replay["records"].items():
        assert r["changes"] == group[k]["changes"]
        assert r["verified"] == group[k]["eligible"]
