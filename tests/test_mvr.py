"""Morphology, classifier isolation and replay safety on independent patients."""

from pathlib import Path
import json
import numpy as np
import pytest
from scripts.arr_cache import split
from scripts.dro_report import read
from scripts.mvr_data import selection, historical, arms
from scripts.mvr_report import sources, groups, report
from scripts.mvr_review import review
from scripts.mvr_train import balance
from scripts.verify_assets import digest
from src.mvr import bank, FIELDS, prepare
from src.mvr_consistency import refine
from src.mvr_policy import gates, merge, evaluate
from src.mvr_scores import margin, scores
from src.research import REPORT


def test_repeated_shape_excludes_self():
    x = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    close, count = bank(x, np.ones(4, bool))
    np.testing.assert_array_equal(count, [1, 1, 0, 0])
    np.testing.assert_allclose(close, [1, 1, 0, 0])
    assert not bank(x, np.array([1, 0, 0, 0], bool))[1].any()


def test_patient_balance_within_class():
    y = np.repeat([0, 2], [60, 40])
    u = np.repeat(["a", "b", "a", "b"], [10, 50, 30, 10])
    w = balance(y, u)
    for c in (0, 2):
        take = y == c
        assert np.isclose(w[take].mean(), 1)
        assert np.isclose(w[take & (u == "a")].sum(), w[take & (u == "b")].sum())


def test_calibrated_monotonic_scores_and_bad_feature_rejection():
    cfg = read("mvr-frozen")
    x = np.zeros((4, len(FIELDS)))
    model = dict(bias=0.0, trees=[[[0, -1, -1], [1, 0, 0], [2, 0, 0], [0.5, 0, 0], [0, -1, 1]]])
    x[:, 0] = [0, 0.5, 0.7, 1]
    np.testing.assert_equal(margin(x, model), [-1, -1, 1, 1])
    for c in ("S", "V"):
        m = cfg[c]
        assert m["slope"] > 0 and m["stats"]["max_share"] < m["stats"]["unweighted_share"]
        assert m["stats"]["scaled"]["ece"] < m["stats"]["raw"]["ece"]
    x[1, 2] = np.nan
    with pytest.raises(ValueError):
        scores(x, cfg)


def test_quota_and_morphology_disagreement():
    x = np.zeros((140, len(FIELDS)))
    for k, v in dict(
        pre=0.65,
        post=1.35,
        sum=2.0,
        call_v=1,
        relative_width=1.5,
        relative_slope=0.6,
        ventricular_support=30,
        anchors=40,
    ).items():
        x[:, FIELDS.index(k)] = v
    p = {"S": np.zeros(140), "V": np.linspace(0.70, 0.95, 140)}
    x[139, FIELDS.index("ventricular_support")] = 0
    x[138, FIELDS.index("normal_shape")] = 0.96
    masks = gates(x, p)
    assert masks["morphology"][1].sum() == 138
    assert np.flatnonzero(masks["balanced"][1]).tolist() == list(range(42, 138))
    for k, v in dict(call_v=0, call_s=1, normal_shape=0.99, local_shape=0.99).items():
        x[:, FIELDS.index(k)] = v
    masks = gates(x, dict(S=np.full(140, 0.92), V=np.zeros(140)))
    assert np.flatnonzero(masks["balanced"][0]).tolist() == list(range(24))


def test_protected_timeline_and_overlap_abstention():
    a = dict(
        p=np.array([100, 400, 700, 1100]),
        base=np.array([0, 4, 3, 6]),
        q=np.array([400, 900, 1500]),
        existing=np.array([True, False, False]),
    )
    s, v = np.array([True, False, True]), np.array([False, True, True])
    p, pred = merge(a, s, v)
    np.testing.assert_equal(p, [100, 400, 700, 900, 1100])
    np.testing.assert_equal(pred, [0, 1, 3, 2, 6])
    np.testing.assert_equal(a["base"], [0, 4, 3, 6])
    for q in ([400, 808, 1500], [100, 900, 1500], [400, 400, 1500]):
        with pytest.raises(ValueError):
            merge(dict(a, q=np.array(q)), s, v)


def test_ordinary_input_no_change_or_special_patient_route():
    a = dict(p=np.arange(360, 3600, 360), pred=np.resize([0, 1, 2, 3, 4], 9))
    row = prepare(np.zeros(3600), 360, a, read("arr-frozen"))
    assert not row["x"].size
    grids, _ = evaluate(row, read("mvr-frozen"))
    for p, pred in grids.values():
        np.testing.assert_equal(p, a["p"])
        np.testing.assert_equal(pred, a["pred"])
    for role in ("train", "calibration"):
        with pytest.raises(ValueError):
            list(review(np.ones(4000), 360, "icentia-" + split()[role][0]))


def test_group_and_waveform_separation():
    dev = historical()
    first, second = selection(), selection(True)
    assert first["arms"] == arms(first["counts"])
    assert list(first["records"]) == list(first["arms"])
    assert list(second["records"]) == [f"p{i:05}" for i in range(1940, 2020)]
    assert not set(first["counts"]) & (set(dev) | set(second["records"]))
    files = [*dev.values(), *first["records"].values(), *second["records"].values()]
    assert len(files) == len({r["dat"] for r in files})
    assert read("mvr-frozen")["roles"] == split()
    for data in (first, second):
        assert set(data["yield"]) == set(data["records"])
        assert all(
            r["sparse"] == (r["raw"] * 60 * r["fs"] < 10 * r["samples"]) for r in data["yield"].values()
        )


def test_per_patient_replay_and_unknown_calls():
    rows = read("mvr-records")
    out = read("mvr-summary")
    assert sources() == out["sources"]
    assert out["records"] == digest(REPORT / "mvr-records.json")
    assert {k: list(v) for k, v in rows.items()} == groups()
    assert json.loads(json.dumps(report(rows), default=lambda v: v.tolist())) == out["groups"]
    for group in rows.values():
        for r in group.values():
            for t in ("36", "54"):
                m = r[t]
                a = np.array(m["before"]["cm"])
                for key in ("score_only", "morphology", "balanced"):
                    b = np.array(m[key]["cm"])
                    np.testing.assert_equal(a[:, [0, 3, 6]], b[:, [0, 3, 6]])
                    np.testing.assert_equal(a[:4].sum(1), b[:4].sum(1))
                    delta = (b - a)[:, 1:3]
                    assert (delta >= 0).all() and (delta.sum(0) <= m[key]["calls"]).all()
                assert (np.array(m["balanced"]["calls"]) <= [24, 96]).all()


def test_incart_impulse_controls():
    archive = read("mvr-controls")
    assert all(digest(Path(k)) == v for k, v in archive["sources"].items())
    assert len(archive["records"]) == 4
    for row in archive["records"].values():
        for t in ("36", "54"):
            a, b = [np.array(row[t][k]) for k in ("before", "after")]
            np.testing.assert_array_equal(a[:, [0, 3]], b[:, [0, 3]])
            np.testing.assert_array_equal(a[:4].sum(1), b[:4].sum(1))


def test_compensatory_timing_and_alternate_shape_veto():
    x = np.zeros((3, len(FIELDS)))
    for k, value in dict(
        anchors=80, call_s=1, local_shape=0.98, normal_shape=0.98, pre=0.72, post=1.30, sum=2.02
    ).items():
        x[:, FIELDS.index(k)] = value
    x[2, FIELDS.index("ventricular_shape")] = 0.96
    prob = dict(S=np.array([0.89, 0.92, 0.92]), V=np.full(3, 0.01))
    assert gates(x, prob)["balanced"][0].all()
    assert refine(x, prob)[0].tolist() == [False, True, False]


def test_rare_shape_requires_support():
    x = np.zeros((2, len(FIELDS)))
    for k, value in dict(
        anchors=50,
        call_v=1,
        relative_width=2.0,
        relative_slope=0.45,
        amplitude_ratio=0.4,
        pre=0.60,
        post=1.4,
        sum=2.0,
        normal_shape=0.4,
    ).items():
        x[:, FIELDS.index(k)] = value
    x[:, FIELDS.index("ventricular_support")] = [1, 2]
    prob = dict(S=np.zeros(2), V=np.full(2, 0.8))
    assert not gates(x, prob)["balanced"][1].any()
    assert refine(x, prob)[1].tolist() == [False, True]


def test_followup_replay_and_separation():
    from scripts.mvr_followup import sources as follow_sources, groups as follow_groups
    from scripts.mvr_repeat import cohort, rank

    data = cohort()
    assert rank(data["counts"]) == list(data["records"])
    earlier = {**historical(), **selection()["records"], **selection(True)["records"]}
    assert not (set(earlier) | set(selection()["counts"])) & set(data["counts"])
    signals = [h["dat"] for h in [*earlier.values(), *data["records"].values()]]
    assert len(signals) == len(set(signals))
    assert set(data["yield"]) == set(data["records"])
    archive = read("mvr-followup")
    assert archive["sources"] == follow_sources()
    rows = archive["records"]
    assert {k: list(v) for k, v in rows.items()} == follow_groups()
    assert json.loads(json.dumps(report(rows), default=lambda v: v.tolist())) == archive["groups"]
    original = read("mvr-records")
    for role, patients in rows.items():
        for key, row in patients.items():
            for t in ("36", "54"):
                r = row[t]
                if role in original:
                    assert r["balanced"] == original[role][key][t]["balanced"]
                a, b = [np.array(r[name]["cm"]) for name in ("before", "refined")]
                np.testing.assert_array_equal(a[:, [0, 3]], b[:, [0, 3]])
                np.testing.assert_array_equal(a[:4].sum(1), b[:4].sum(1))
                assert (b[:, 1:3] >= a[:, 1:3]).all()
