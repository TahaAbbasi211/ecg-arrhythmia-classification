"""Patient thresholding and selective rhythm rescue regressions."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.arm_calibrate import calibrate, development, sources as calibration_sources
from scripts.arm_data import manifest, rank, used
from scripts.arm_report import events, groups, sources, table
from scripts.arm_review import review
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.arm import cutoff, policy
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
        nearby=4,
        ratio=0.66,
        recent=0.79,
        future=0.76,
        mad=0.10,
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
    )
    return dict(
        pred=pred,
        p=np.arange(len(pred)) * 360,
        query=np.flatnonzero(pred == 1),
        dense=False,
        **{k: np.full(n, v) for k, v in values.items()},
    )


def test_adaptive_floor_and_threshold_equality():
    a = timeline()
    a["mad"][0] = 0.01
    original = a["pred"].copy()
    grids, d = policy(a, 0.88)
    assert d["floor"] == 0.10 and d["suppress"].all()
    assert not policy(a, d["score"][0])[1]["suppress"].any()
    np.testing.assert_equal(a["pred"], original)
    for p, labels in grids.values():
        np.testing.assert_equal(a["p"], p)
        np.testing.assert_equal(original[:5], labels[:5])
    assert (grids["adaptive"][1][5:] == 4).all()
    assert (grids["timing_only"][1][5:] == 1).all()


@pytest.mark.parametrize(
    "field,value",
    [
        ("members", 11),
        ("corr", 0.95),
        ("valid", False),
        ("similarity", 0.75),
        ("before", 0),
        ("future", 0),
        ("coverage", 11),
        ("scale", 2.26),
        ("ratio", 0.64),
        ("scatter", 0.035),
        ("repeat", 0.17),
    ],
)
def test_weak_or_incomplete_context_keeps_borderline_s(field, value):
    a = timeline()
    a[field][:] = value
    assert not policy(a, 0.88)[1]["suppress"].any()


@pytest.mark.parametrize("n", [0, 1, 11])
def test_insufficient_repetition(n):
    assert not policy(timeline(n), 0.88)[1]["suppress"].any()


def test_timing_requires_support_and_respects_changed_shape():
    a = timeline(4)
    for name in ("coupling", "short", "long"):
        a[name][:] = 1
    a["ms"][0] = 0.90
    a["maximum"][0] = 0.50
    a["similarity"][:] = 0.20
    grids, d = policy(a, 0.88)
    assert d["timing"].all() and d["protected"][0]
    np.testing.assert_equal(grids["adaptive"][1][-4:], [1, 4, 4, 4])
    a["coverage"][:2] = 0
    assert not policy(a, 0.88)[1]["suppress"].any()


def test_dense_and_prior_abstentions_are_preserved():
    a = timeline()
    a["dense"] = True
    assert not policy(a, 0.88)[1]["suppress"].any()
    a["dense"] = False
    for name in ("coupling", "short", "long"):
        a[name][:] = 1
    a["local"][:] = 3
    grids, d = policy(a, 0.88)
    assert not d["suppress"].any()
    assert (grids["previous"][1][5:] == 4).all()


@pytest.mark.parametrize("values", [[], [np.nan], [np.inf], [-0.1], [[1]]])
def test_invalid_threshold_inputs(values):
    with pytest.raises(ValueError):
        cutoff(values)


def test_calibration():
    assert cutoff([0.801, 0.841, 0.862]) == 0.87
    with pytest.raises(ValueError):
        policy(timeline(), np.nan)
    with pytest.raises(ValueError):
        list(review([], 250, "unknown"))
    frozen = read("arm-frozen")
    assert frozen.pop("sources") == calibration_sources()
    assert calibrate(frozen["patients"]) == frozen
    assert set(frozen["patients"]) == set(development())
    assert frozen["threshold"] == 0.88
    assert frozen["changed_when_omitted"]["p02571"]["would_lose_s"]


def test_independent_mixed_screen():
    data = manifest()
    prior = used()
    assert not set(data["counts"]) & set(prior)
    assert data["arms"] == rank(data["counts"])
    assert set(data["arms"]) == set(data["records"]) == set(data["yield"])
    hashes = [r["dat"] for r in [*prior.values(), *data["records"].values()]]
    assert len(hashes) == len(set(hashes))
    for k, row in data["yield"].items():
        assert data["counts"][k]["N"] >= 100 and data["counts"][k]["S"] > 0
        assert row["sparse"] == (row["raw"] * 60 * row["fs"] < row["samples"] * 10)


def test_archives():
    archive = read("arm-results")
    data = manifest()
    rows = archive["records"]
    prior = development()
    assert set(rows["development"]) == set(prior)
    assert set(rows["held"]) == {k for k, r in data["yield"].items() if r["sparse"]}
    assert archive["sources"] == sources()
    actual = groups(rows, data["arms"])
    assert json.loads(json.dumps(actual, default=lambda v: v.tolist())) == archive["groups"]
    assert events(rows) == (REPORT / "arm-events.csv").read_text()
    assert table(rows) == (REPORT / "arm-patients.csv").read_text()
    for k, r in (rows["development"] | rows["held"]).items():
        assert len(set(e[0] for e in r["events"])) == len(r["events"])
        for j, t in enumerate(("36", "54"), 2):
            base = np.array(r[t]["previous"]["cm"])
            if k in prior:
                np.testing.assert_equal(base, prior[k][t]["adaptive"]["cm"])
            else:
                assert base[1].sum() == data["counts"][k]["S"]
            for v in r[t].values():
                cm = np.array(v["cm"])
                np.testing.assert_equal(cm[:, [0, 2, 3, 5, 6]], base[:, [0, 2, 3, 5, 6]])
                np.testing.assert_equal(cm.sum(1), base.sum(1))
            cm = np.array(r[t]["adaptive"]["cm"])
            change = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
            change[4] = 0
            np.testing.assert_equal(base[:, 1] - cm[:, 1], change)
            assert r[t]["previous"]["calls"][0] - r[t]["adaptive"]["calls"][0] == len(r["events"])
            assert cm[1, 1] == base[1, 1]
    for t in ("36", "54"):
        record = rows["development"]["p02571"][t]
        assert record["previous"]["cm"][0][1] == 64
        assert record["adaptive"]["cm"][0][1] == 55
        assert record["adaptive"]["cm"][1][1] == 91
        assert rows["development"]["p02833"][t]["adaptive"]["cm"][2][2] == 1450


def test_impulse_controls():
    data = read("arm-controls")
    assert all(digest(Path(k)) == h for k, h in data["sources"].items())
    old = read("acp-controls")
    for t in ("36", "54"):
        assert sum(sum(r[t]["previous"][3]) for r in data["records"].values()) == 134
        for k, r in data["records"].items():
            assert old["records"][k][t]["adaptive"] == r[t]["previous"] == r[t]["adaptive"]
