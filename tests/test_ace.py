"""Regression checks for selective automatic N correction and patient splits."""

from pathlib import Path
import json
import numpy as np
import pytest
from scripts.ace_data import history, rank, selection
from scripts.ace_report import groups, events, table, sources
from scripts.ace_review import review
from scripts.ace_audit import corrections, sources as audit_sources
from scripts.ace_train import TARGETS, development, limits, optimize, sources as training_sources
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.ace import COLUMNS, confidence, features, observations, policy
from src.research import REPORT


def timeline(n=12):
    pred = np.r_[[0, 2, 3, 4, 6], np.ones(n, int)]
    values = dict(
        coverage=30,
        coupling=0.67,
        short=0.68,
        long=0.68,
        past=0.67,
        repeat=0.45,
        scatter=0.05,
        nearby=8,
        ratio=0.63,
        recent=0.72,
        future=0.76,
        mad=0.06,
        valid=True,
        members=32,
        compact=0.90,
        similarity=0.90,
        corr=0.99,
        scale=1.0,
        before=1,
        after=0,
        local=2,
        ms=0.0,
        stability=0.95,
        agreement=0.92,
        maximum=0.82,
        support=24,
        rr=0.80,
        l=0.72,
        pcorr=0.95,
        minimum=0.80,
        repeats=2,
    )
    return dict(
        pred=pred,
        p=np.arange(len(pred)) * 360,
        query=np.flatnonzero(pred == 1),
        dense=False,
        **{k: np.full(n, v) for k, v in values.items()},
    )


def test_new_repeated_route_and_preservation():
    a = timeline()
    original = a["pred"].copy()
    frozen = read("ace-frozen")
    grids, d = policy(a, frozen)
    assert d["expanded"].all() and not d["eligible"].any()
    assert d["correct"].all() and (d["route"] == "cycles").all()
    np.testing.assert_equal(grids["restricted"][1], original)
    np.testing.assert_equal(grids["adaptive"][1][5:], 0)
    for peaks, labels in grids.values():
        np.testing.assert_equal(peaks, a["p"])
        np.testing.assert_equal(labels[:5], original[:5])
    np.testing.assert_equal(original, a["pred"])
    frozen["limits"][0] = d["evidence"][0].max()
    assert not policy(a, frozen)[1]["correct"].any()


@pytest.mark.parametrize(
    "key,value",
    [
        ("members", 11),
        ("coverage", 0),
        ("valid", False),
        ("corr", 0.95),
        ("stability", 0.85),
        ("agreement", 0.9),
        ("repeats", 1),
        ("ms", 0.8),
        ("scatter", 0.1),
        ("scale", 0.3),
    ],
)
def test_cycles_require_local_evidence(key, value):
    a = timeline()
    a[key][:] = value
    assert not policy(a, read("ace-frozen"))[1]["correct"].any()


@pytest.mark.parametrize("n", [0, 1, 2])
def test_short_timelines(n):
    assert not policy(timeline(n), read("ace-frozen"))[1]["correct"].any()


def test_dense_and_invalid_input():
    a = timeline()
    a["dense"] = True
    cfg = read("ace-frozen")
    assert not policy(a, cfg)[1]["correct"].any()
    cfg["limits"][0] = float("nan")
    with pytest.raises(ValueError):
        policy(a, cfg)
    with pytest.raises(ValueError):
        list(review([], 250, "unknown"))


def test_confidence_and_invariance():
    f = read("ace-frozen")
    _, d = observations(timeline(), f["previous"])
    x = features(d)
    assert x.shape == (12, len(COLUMNS))
    np.testing.assert_allclose(x, features(dict(d, rr=d["rr"] + 1)))
    low, mid, high = confidence(x, f["model"])
    assert (low <= mid).all() and (mid <= high).all()
    for key, value in [("columns", []), ("scale", np.zeros(len(COLUMNS))), ("coef", [[0.0]])]:
        with pytest.raises(ValueError):
            confidence(x, dict(f["model"], **{key: value}))


def test_patient_balanced_loss():
    x = np.array([[0.0, 1.0], [0.2, 1.0], [1.0, 1.0], [2.0, 1.0]])
    y = np.array([0, 0, 1, 1])
    g = np.arange(4)
    w = optimize(x, y, g)
    assert w[0] > 0
    ix = [0, 1, 2, 3, 3, 3, 3, 3]
    np.testing.assert_allclose(w, optimize(x[ix], y[ix], g[ix]), atol=1e-7)
    with pytest.raises(ValueError):
        optimize(x, y * 0, g)


def test_frozen_calibration():
    cfg = read("ace-frozen")
    assert cfg["sources"] == training_sources()
    assert cfg["previous"] == read("lrc-frozen")
    patients = cfg["model"]["patients"]
    assert len(set(patients)) == len(patients) == 174
    assert not set(TARGETS) & set(patients)
    assert set(patients) | set(cfg["maxima"]) <= set(development())
    assert cfg["model"]["counts"] == [7342, 822]
    np.testing.assert_allclose(cfg["limits"], limits(cfg["maxima"]))
    assert limits({"x": [0, 0.601, 0.8]})[0] > 1
    for k, r in cfg["omitted"].items():
        alt = limits({j: v for j, v in cfg["maxima"].items() if j != k})
        np.testing.assert_allclose(alt, r["limits"])


def test_f_controls():
    controls = read("ace-controls")
    assert all(digest(Path(k)) == h for k, h in controls["sources"].items())
    prior = read("lrc-controls")["records"]
    for k, v in controls["records"].items():
        for t in ("36", "54"):
            assert prior[k][t]["adaptive"] == v[t]["previous"] == v[t]["adaptive"]


def test_screen():
    d = selection()
    prior = history()
    assert not set(prior) & set(d["counts"])
    assert rank(d["counts"]) == d["arms"]
    assert set(d["arms"]) == set(d["records"]) == set(d["yield"])
    hashes = [v["dat"] for v in [*prior.values(), *d["records"].values()]]
    assert len(hashes) == len(set(hashes))
    for k, v in d["yield"].items():
        assert v["sparse"] == (v["raw"] * 60 * v["fs"] < v["samples"] * 10)
        assert d["counts"][k]["N"] >= 100
        assert (d["arms"][k] == "negative") == (d["counts"][k]["S"] == 0)
    with pytest.raises(ValueError):
        rank({})


def test_archives():
    d = selection()
    results = read("ace-results")
    prior = development()
    rows = results["records"]
    assert results["sources"] == sources()
    assert set(rows["development"]) == set(prior)
    assert set(rows["held"]) == {k for k, v in d["yield"].items() if v["sparse"]}
    assert (
        json.loads(json.dumps(groups(rows, d["arms"]), default=lambda v: v.tolist()))
        == results["groups"]
    )
    assert events(rows) == (REPORT / "ace-events.csv").read_text()
    assert corrections(rows) == (REPORT / "ace-corrections.csv").read_text()
    assert table(rows) == (REPORT / "ace-patients.csv").read_text()
    for k, r in (rows["development"] | rows["held"]).items():
        assert len({e[0] for e in r["events"]}) == len(r["events"]) <= r["expanded"]
        assert r["entered"] == r["eligible"] + r["newly_eligible"] <= r["candidates"]
        for j, t in enumerate(("36", "54"), 2):
            base = np.array(r[t]["previous"]["cm"])
            if k in prior:
                np.testing.assert_equal(base, prior[k][t]["adaptive"]["cm"])
            else:
                assert base[1].sum() == d["counts"][k]["S"]
            for v in r[t].values():
                cm = np.array(v["cm"])
                np.testing.assert_equal(base[:, 2:], cm[:, 2:])
                np.testing.assert_equal(base.sum(1), cm.sum(1))
                assert (cm[:, 1] <= base[:, 1]).all()
            cm = np.array(r[t]["adaptive"]["cm"])
            delta = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
            delta[4] = 0
            np.testing.assert_equal(base[:, 1] - cm[:, 1], delta)
            np.testing.assert_equal(cm[:, 0] - base[:, 0], delta)
            assert r[t]["previous"]["calls"][0] - r[t]["adaptive"]["calls"][0] == len(r["events"])
            # The first frozen rule failed this screen. Retain its actual loss.
            assert base[1, 1] - cm[1, 1] == (8 if k == "p09770" else 0)
    for t in ("36", "54"):
        for k, old, new, tp in (("p02571", 50, 46, 91), ("p08330", 104, 80, 82), ("p09392", 107, 49, 0)):
            record = rows["development"][k][t]
            assert record["previous"]["cm"][0][1] == old
            assert record["adaptive"]["cm"][0][1] == new
            assert record["adaptive"]["cm"][1][1] == tp
            assert record["adaptive"]["cm"][0][0] - record["previous"]["cm"][0][0] == old - new
        assert rows["development"]["p02833"][t]["adaptive"]["cm"][2][2] == 1450


def test_audit():
    audit = read("ace-audit")
    assert audit["sources"] == audit_sources()
    rows = read("ace-results")["records"]
    audited = {k: r for k, r in rows["development"].items() if r["eligible"] or r["expanded"]} | rows[
        "held"
    ]
    assert set(audit["records"]) == set(audited)
    for k, r in audited.items():
        for t in ("36", "54"):
            row = audit["records"][k][t]
            assert sum(row["all"]) == r["candidates"]
            assert sum(row["earlier"]) == r["eligible"]
            assert sum(row["new"]) == r["newly_eligible"]
            assert sum(row["current"]) == r["expanded"]
            assert sum(row["corrected"]) == len(r["events"])
            assert np.all(np.array(row["stable"]) <= row["corrected"])
            assert len(row["drop_one"]) == len(row["strict_drop_one"]) == 7
            assert np.all(np.array(row["strict_drop_one"]) <= row["drop_one"])
