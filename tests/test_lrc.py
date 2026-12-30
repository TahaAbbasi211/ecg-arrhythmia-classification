"""Local rhythm segmentation, training separation and paired patient outcomes."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.lrc_data import selection, history, rank
from scripts.lrc_labels import development
from scripts.lrc_report import groups, events, table, sources
from scripts.lrc_review import review
from scripts.lrc_train import pairs, fit, limits, TARGETS, sources as training_sources
from scripts.verify_assets import digest
from src.lrc import COLUMNS, segments, policy, project
from src.research import REPORT


def timeline(n=12):
    pred = np.r_[[0, 2, 3, 4, 6], np.ones(n, int)]
    values = dict(
        coverage=30,
        coupling=0.67,
        short=0.68,
        long=0.68,
        past=0.67,
        repeat=0.25,
        scatter=0.05,
        nearby=5,
        ratio=0.63,
        recent=0.80,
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


def test_segment_breaks():
    peaks = np.array([0, 20, 40, 60, 80, 141, 201, 261, 321, 322]) * 360
    period = np.r_[np.ones(3), np.full(7, 1.20)]
    assert list(segments(peaks, period)) == [slice(0, 3), slice(3, 5), slice(5, 9), slice(9, 10)]
    period = np.ones(len(peaks))
    period[3] = 1.3
    assert list(segments(peaks, period))[0] == slice(0, 5)
    with pytest.raises(ValueError):
        list(segments(peaks[::-1], period))
    period[2] = np.nan
    with pytest.raises(ValueError):
        list(segments(peaks, period))


def triplets():
    x = np.zeros((5, len(COLUMNS)))
    x[:2, 0] = 1.0
    return dict(
        truth=np.tile([0, 0, 1, 1, 4], (2, 1)),
        segment=np.zeros(5, int),
        size=np.full(5, 5),
        peaks=np.arange(5) * 360,
        x=x,
    )


def test_temporal_pair_exclusions():
    d = triplets()
    assert list(pairs(d)) == [(0, 1, 2), (1, 0, 2), (2, 3, 1), (3, 2, 1)]
    d["truth"][1, 1] = 1
    assert list(pairs(d)) == [(2, 3, 0), (3, 2, 0)]
    d["segment"][:2] = 1
    assert not list(pairs(d))
    d = triplets()
    d["peaks"][2:] += 90 * 360
    assert not list(pairs(d))


def test_direction_and_fit_separation():
    d = triplets()
    model = fit(dict(other=d, p02571=d, p08330=d))
    assert model["triplets"] == {"other": 4}
    z = project(d, model)
    assert z[0] > z[2] and (abs(z) <= 1).all()
    with pytest.raises(ValueError):
        fit({"p02571": d})
    model["scale"][0] = 0
    with pytest.raises(ValueError):
        project(d, model)


def test_boundary_and_preserved_labels():
    frozen = read("lrc-frozen")
    a = timeline()
    old = a["pred"].copy()
    grids, d = policy(a, frozen)
    assert d["eligible"].all() and d["suppress"].all()
    np.testing.assert_allclose(d["contrast"], 0)
    np.testing.assert_equal(grids["adaptive"][1][5:], 4)
    np.testing.assert_equal(a["pred"], old)
    for p, pred in grids.values():
        np.testing.assert_equal(p, a["p"])
        np.testing.assert_equal(pred[:5], old[:5])
    frozen["limits"]["adaptive"][1] = d["adaptive"][0]
    assert not policy(a, frozen)[1]["suppress"].any()
    frozen["limits"]["adaptive"][1] = np.nan
    with pytest.raises(ValueError):
        policy(a, frozen)


@pytest.mark.parametrize("n", [0, 1, 3, 11])
def test_small_samples(n):
    assert not policy(timeline(n), read("lrc-frozen"))[1]["suppress"].any()


@pytest.mark.parametrize(
    "key,value",
    [
        ("valid", False),
        ("before", 0),
        ("coverage", 11),
        ("future", 0),
        ("rr", 0.5),
        ("pcorr", 0.5),
        ("repeat", 0.1),
        ("repeat", 0.45),
        ("members", 11),
        ("corr", 0.95),
    ],
)
def test_weak_evidence(key, value):
    a = timeline()
    a[key][:] = value
    assert not policy(a, read("lrc-frozen"))[1]["suppress"].any()


def test_protected_dense_and_changed_wave():
    a = timeline()
    a["dense"] = True
    assert not policy(a, read("lrc-frozen"))[1]["suppress"].any()
    a["dense"] = False
    a["ms"][:] = 0.95
    a["maximum"][:] = 0.40
    assert not policy(a, read("lrc-frozen"))[1]["suppress"].any()
    with pytest.raises(ValueError):
        list(review([], 250, "invalid"))


def test_frozen_training():
    frozen = read("lrc-frozen")
    assert frozen["sources"] == training_sources()
    fit_counts = frozen["model"]["triplets"]
    assert not set(TARGETS) & set(fit_counts)
    assert set(fit_counts) <= set(development())
    assert len(fit_counts) == 43 and sum(fit_counts.values()) == 1525
    for name, v in limits(frozen["maxima"]).items():
        np.testing.assert_equal(v, frozen["limits"][name])
    assert frozen["omitted"]["p02571"]["lost"] == [2, 2]


def test_controls():
    controls = read("lrc-controls")
    assert all(digest(Path(p)) == v for p, v in controls["sources"].items())
    previous = read("arm-controls")["records"]
    for k, row in controls["records"].items():
        for t in ("36", "54"):
            assert previous[k][t]["adaptive"] == row[t]["previous"] == row[t]["adaptive"]


def test_screen():
    d = selection()
    prior = history()
    assert rank(d["counts"]) == d["arms"]
    assert not set(d["counts"]) & set(prior)
    hashes = [v["dat"] for v in [*prior.values(), *d["records"].values()]]
    assert len(set(hashes)) == len(hashes)
    assert set(d["arms"]) == set(d["records"]) == set(d["yield"])
    for k, v in d["yield"].items():
        assert v["sparse"] == (v["raw"] * 60 * v["fs"] < 10 * v["samples"])
        assert d["counts"][k]["N"] >= 100
        assert (d["arms"][k] == "negative") == (d["counts"][k]["S"] == 0)
    with pytest.raises(ValueError):
        rank({})


def test_archives():
    data = read("lrc-results")
    d = selection()
    prior = development()
    rows = data["records"]
    assert data["sources"] == sources()
    assert set(rows["development"]) == set(prior)
    assert set(rows["held"]) == {k for k, v in d["yield"].items() if v["sparse"]}
    assert (
        json.loads(json.dumps(groups(rows, d["arms"]), default=lambda v: v.tolist())) == data["groups"]
    )
    assert events(rows) == (REPORT / "lrc-events.csv").read_text()
    assert table(rows) == (REPORT / "lrc-patients.csv").read_text()
    for k, r in (rows["development"] | rows["held"]).items():
        assert len({e[0] for e in r["events"]}) == len(r["events"]) <= r["eligible"]
        for j, t in enumerate(("36", "54"), 2):
            base = np.array(r[t]["previous"]["cm"])
            if k in prior:
                np.testing.assert_equal(base, prior[k][t]["adaptive"]["cm"])
            else:
                assert base[1].sum() == d["counts"][k]["S"]
            for v in r[t].values():
                cm = np.array(v["cm"])
                np.testing.assert_equal(cm[:, [0, 2, 3, 5, 6]], base[:, [0, 2, 3, 5, 6]])
                np.testing.assert_equal(cm.sum(1), base.sum(1))
            cm = np.array(r[t]["adaptive"]["cm"])
            delta = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
            delta[4] = 0
            np.testing.assert_equal(base[:, 1] - cm[:, 1], delta)
            assert r[t]["previous"]["calls"][0] - r[t]["adaptive"]["calls"][0] == len(r["events"])
            assert base[1, 1] == cm[1, 1]
    for t in ("36", "54"):
        for k, old, new, tp in (("p02571", 55, 50, 91), ("p08330", 120, 104, 82)):
            r = rows["development"][k][t]
            assert r["previous"]["cm"][0][1] == old
            assert r["adaptive"]["cm"][0][1] == new and r["adaptive"]["cm"][1][1] == tp
        assert rows["development"]["p02833"][t]["adaptive"]["cm"][2][2] == 1450


def test_audit():
    audit = read("lrc-audit")
    assert all(digest(Path(k)) == v for k, v in audit["sources"].items())
    assert set(audit["refits"]) == set(read("lrc-frozen")["model"]["triplets"])
    for j in range(2):
        for field, expected in (("lost", 11), ("strict_lost", 0)):
            affected = sum(any(v[field][j] for v in r.values()) for r in audit["refits"].values())
            assert affected == expected
        assert sum(v[j] for v in audit["retained"].values()) == 20
    rows = read("lrc-results")["records"]
    audited = {k: r for k, r in rows["development"].items() if r["events"]} | rows["held"]
    assert set(audited) == set(audit["replay"])
    for k, r in audited.items():
        for t in ("36", "54"):
            cm = np.asarray(r[t]["adaptive"]["cm"])
            assert audit["replay"][k][t]["remaining"] == cm[:, 1].sum() - cm[1, 1]
