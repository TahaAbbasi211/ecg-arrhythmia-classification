"""Regression tests for the fixed coupling, clustering and time-consistency study."""

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from scripts.acp_cache import development, held
from scripts.acp_data import selection, previous, rank, burden
from scripts.acp_report import groups, table, events, sources
from scripts.acp_review import review
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.acp import modes, timing, SHAPE, TIMING
from src.acp_policy import policy
from src.research import REPORT


def timeline(n=20):
    pred = np.r_[[0, 2, 3, 4, 6], np.ones(n, int)]
    data = dict(
        coverage=30,
        coupling=0.98,
        short=0.98,
        long=0.99,
        past=0.98,
        ahead=0.98,
        repeat=0.1,
        scatter=0.02,
        nearby=5,
        ratio=1.0,
        members=50,
        valid=True,
        compact=0.95,
        similarity=0.96,
        scale=1.0,
        before=4,
        after=1,
        local=10,
    )
    return dict(
        pred=pred,
        p=np.arange(len(pred)) * 360,
        query=np.flatnonzero(pred == 1),
        dense=False,
        **{k: np.full(n, v) for k, v in data.items()},
    )


def test_regular_keeps_peak_times_and_other_calls():
    a = timeline()
    old = a["pred"].copy()
    grids, d = policy(a)
    assert d["suppress"].all() and (d["reason"] == "regular").all()
    for p, pred in grids.values():
        np.testing.assert_equal(p, a["p"])
        np.testing.assert_equal(pred[:5], old[:5])
    np.testing.assert_equal(a["pred"], old)
    assert (grids["adaptive"][1][5:] == 4).all()


@pytest.mark.parametrize(
    "field,value",
    [
        ("coverage", 0),
        ("similarity", 0.69),
        ("valid", False),
        ("compact", 0.80),
        ("members", 11),
        ("local", 2),
        ("scale", 0.45),
        ("scale", 2.25),
        ("nearby", 2),
    ],
)
def test_missing_or_inconsistent_evidence_stays_s(field, value):
    a = timeline()
    a[field][:] = value
    assert not policy(a)[1]["suppress"].any()


def test_ablation_and_dense_ventricular_protection():
    a = timeline()
    a["before"][:] = 0
    grids, d = policy(a)
    assert d["suppress"].all() and (grids["bilateral"][1][5:] == 1).all()
    a["after"][:] = 0
    grids, d = policy(a)
    assert not d["suppress"].any() and (grids["cluster"][1][5:] == 4).all()
    a["dense"] = True
    assert all(np.array_equal(pred, a["pred"]) for _, pred in policy(a)[0].values())


def test_tail_requires_distribution_and_temporal_context():
    a = timeline()
    for name in ("short", "long", "past"):
        a[name][:] = 0.68
    a["repeat"][:] = 0.3
    a["ratio"][:] = 0.69
    a["coupling"][:] = np.linspace(0.64, 0.74, 20)
    assert policy(a)[1]["reason"][-1] == "tail"
    a["coupling"][:19] = 0.66
    assert not policy(a)[1]["suppress"].any()
    a["coupling"][:] = np.linspace(0.64, 0.74, 20)
    a["ratio"][:] = 0.60
    assert not policy(a)[1]["suppress"].any()


def test_irregular_requires_dispersion_at_two_scales():
    a = timeline(8)
    a["nearby"][:] = 1
    a["repeat"][:] = 0.3
    a["scatter"][:] = 0.11
    a["scatter"][0] = 0.05
    d = policy(a)[1]
    assert not d["suppress"][0] and (d["reason"][1:] == "irregular").all()
    a["scatter"][:5] = 0.05
    assert not policy(a)[1]["suppress"].any()


def test_empty_and_inconsistent_timelines():
    assert not policy(timeline(0))[1]["suppress"].any()
    a = timeline()
    a["query"][0] = 0
    with pytest.raises(ValueError):
        policy(a)
    a = timeline()
    a["p"][1] = 0
    with pytest.raises(ValueError):
        policy(a)


def test_coupling_ignores_weak_peaks_and_does_not_wrap():
    p = 360 * np.arange(61)
    q = np.sort(np.r_[p, p[30] + 120])
    b = dict(q=q, safe=np.isin(q, p), height=np.ones(len(q)), band1=np.full(len(q), 4.0))
    out = dict(zip(TIMING, timing(q, b), strict=True))
    for key in ("coupling", "short", "past", "ahead", "long"):
        np.testing.assert_equal(out[key][[0, 30, 31, -1]], [0, 1, 0, 0])
    assert out["nearby"][30] == 22 and out["scatter"][30] == 0
    assert not timing(q, dict(q=np.array([], int))).any()


def test_clustering_separates_regular_morphologies_and_counts_neighbors():
    p = 360 * np.arange(121)
    w = np.zeros((len(p), 3))
    w[::2, 0] = 1.0
    w[1::2, 1] = 1.0
    query = np.array([60])
    anchors = np.arange(len(p)) != 60
    with threadpool_limits(1):
        d = dict(zip(SHAPE, modes(p, w, np.ones(len(p)), anchors, query), strict=True))
    assert d["similarity"][0] == pytest.approx(1.0)
    assert d["members"][0] == 60
    assert d["before"][0] == d["after"][0] == 30
    assert d["margin"][0] == pytest.approx(1.0)
    assert not modes(p, w, np.ones(len(p)), p < 360 * 29, query).any()


def test_constant_clusters_and_no_local_match():
    p = np.arange(40) * 360
    p[-1] += 360 * 100
    w = np.tile([1.0, 0.0], (40, 1))
    with threadpool_limits(1):
        d = dict(zip(SHAPE, modes(p, w, np.ones(len(p)), p < p[-1], np.array([39])), strict=True))
    assert d["members"][0] == 39 and d["local"][0] == 0
    assert d["before"][0] == d["after"][0] == 0


def test_screen_ignores_nonbeat_symbols():
    rr = np.full(48, 360)
    rr[24] = 240
    ann = SimpleNamespace(sample=np.r_[0, np.cumsum(rr)], symbol=["+"] + ["N"] * 47 + ["S"])
    assert burden(ann) == dict(early=1, S=1)
    with pytest.raises(ValueError):
        rank({})


def test_invalid_person():
    with pytest.raises(ValueError, match="Invalid patient"):
        list(review(np.zeros(3000), 250, "invalid"))


def test_separation_and_detector_gate():
    d = selection()
    used = previous()
    assert not set(d["counts"]) & set(used)
    assert rank(d["counts"]) == d["arms"]
    assert set(d["arms"]) == set(d["records"]) == set(d["yield"])
    hashes = [r["dat"] for r in [*used.values(), *d["records"].values()]]
    assert len(hashes) == len(set(hashes))
    for k, r in d["yield"].items():
        assert r["sparse"] == (r["raw"] * 60 * r["fs"] < 10 * r["samples"])
        assert (d["arms"][k] == "negative") == (d["counts"][k]["S"] == 0)


def test_archived_patient_and_event_results():
    d = read("acp-results")
    rows = d["records"]
    old = development()
    assert d["sources"] == sources()
    assert set(rows["development"]) == set(old)
    assert set(rows["held"]) == set(held())
    assert json.loads(json.dumps(groups(rows), default=lambda v: v.tolist())) == d["groups"]
    assert events(rows) == (REPORT / "acp-events.csv").read_text()
    assert table(rows) == (REPORT / "acp-patients.csv").read_text()
    for records in rows.values():
        for k, r in records.items():
            assert len({event[0] for event in r["events"]}) == len(r["events"]) == r["abstentions"]
            for j, t in enumerate(("36", "54"), 2):
                if k in old:
                    assert r[t]["previous"] == old[k][t]["adaptive"]
                a, b = [np.asarray(r[t][name]["cm"]) for name in ("previous", "adaptive")]
                np.testing.assert_equal(a[:, [0, 2, 3, 5, 6]], b[:, [0, 2, 3, 5, 6]])
                np.testing.assert_equal(a.sum(1), b.sum(1))
                delta = np.bincount(["NSVFQU".index(v[j]) for v in r["events"]], minlength=6)
                delta[4] = 0
                np.testing.assert_equal(a[:, 1] - b[:, 1], delta)
                assert r[t]["previous"]["calls"][0] - r[t]["adaptive"]["calls"][0] == r["abstentions"]
    for t in ("36", "54"):
        target = rows["development"]["p02571"][t]
        assert target["previous"]["cm"][0][1] == 81
        assert target["adaptive"]["cm"][0][1] == 64
        assert target["adaptive"]["cm"][1][1] == target["previous"]["cm"][1][1] == 91
        assert rows["development"]["p02833"][t]["adaptive"]["cm"][2][2] == 1450
        assert np.array(rows["development"]["p03956"][t]["adaptive"]["cm"])[:, 1].sum() == 0


def test_anchor_perturbations():
    rows = read("acp-results")["records"]
    for name, records in read("acp-stability").items():
        assert set(records) == {k for k, r in rows[name].items() if r["abstentions"]}
        for k, r in records.items():
            assert abs(r["even"]["anchors"] - r["odd"]["anchors"]) <= 1
            assert sum(r["both"]) <= rows[name][k]["abstentions"]
            for key in ("even", "odd"):
                assert (np.array(r["both"]) <= r[key]["retained"]).all()
                assert (np.array(r[key]["retained"]) <= r[key]["withdrawn"]).all()


def test_controls():
    d = read("acp-controls")
    assert len(d["records"]) == 4
    assert all(digest(Path(k)) == v for k, v in d["sources"].items())
    for t in ("36", "54"):
        assert sum(sum(r[t]["previous"][3]) for r in d["records"].values()) == 134
        for r in d["records"].values():
            a, b = [np.array(r[t][n]) for n in ("previous", "adaptive")]
            np.testing.assert_equal(a[:, [0, 2, 3, 5, 6]], b[:, [0, 2, 3, 5, 6]])
