"""Reconstruction, patient-local evidence and blinded selective replay checks."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.arr_cache import split, fresh
from scripts.arr_data import manifest, previous
from scripts.arr_review import review
from scripts.arr_report import report, sources
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.arr import reconstruct, templates, features, FIELDS
from src.arr_policy import margin, classify
from src.arr_consistency import stable
from src.research import REPORT


def test_reconstructed_clock_preserves_real_gaps():
    d = np.full(80, 300)
    d[10] = 600
    d[20:22] = [185, 370]
    d[50:] = 240
    p = np.r_[0, np.cumsum(d)]
    before = p.copy()
    pre, post, rr, noise = reconstruct(p)
    assert rr[11] == 300 and pre[11] == post[10] == 2
    assert rr[21] == 300 and rr[-4] == 240 and noise[30] == 0
    np.testing.assert_array_equal(p, before)
    with pytest.raises(ValueError):
        reconstruct(np.array([1, 3, 3]))


def test_robust_patient_template_and_insufficient_anchors():
    t = np.arange(360 * 60) / 360
    x = np.exp(-0.5 * ((t % 1 - 0.5) / 0.02) ** 2)
    x[360 * 30 : 360 * 31] *= -1
    p = np.arange(60) * 360 + 180
    good = np.ones(60, bool)
    good[30] = False
    a = templates(x, 360, p, good)
    assert a[20, 0] > 0.99 and a[30, 0] < -0.95
    assert a[20, 3] > 0.99 and a[30, 3] < -0.95
    assert not templates(x, 360, p, ~good).any()
    np.testing.assert_allclose(templates(-x, 360, p, good), a)


def test_no_rescue_preserves_existing_labels():
    p = np.arange(12) * 360 + 180
    pred = np.resize([0, 1, 2, 3, 4, 6], 12)
    out, labels, idx, x = features(np.zeros(360 * 12), 360, dict(p=p, pred=pred))
    np.testing.assert_equal(out, p)
    assert not len(idx)
    policies, _, _ = classify(labels, idx, x, read("arr-frozen"))
    for v in policies.values():
        np.testing.assert_equal(v, pred)


def test_exported_tree_routing_and_invalid_features():
    model = dict(bias=1.0, trees=[[[0, -1, -1], [1, 0, 0], [2, 0, 0], [0.5, 0, 0], [0, 2, 3]]])
    x = np.zeros((3, len(FIELDS)))
    x[:, 0] = [0, 0.5, 1]
    np.testing.assert_equal(margin(x, model), [3, 3, 4])
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        margin(x, model)


def test_no_override_or_unreliable_templates():
    cfg = read("arr-frozen")
    x = np.zeros((1, len(FIELDS)))
    idx = np.array([0])
    for c in (0, 1, 2, 3, 6):
        with pytest.raises(ValueError):
            classify(np.array([c]), idx, x, cfg)
    strong = dict(bias=9.0, trees=[], slope=1.0, offset=0.0)
    weak = dict(strong, bias=-9.0)
    cfg.update(s=strong, n=weak)
    for k, v in dict(pre=0.65, post=1.0, sum=1.65, local_similarity=0.98).items():
        x[:, FIELDS.index(k)] = v
    labels = np.array([4])
    assert classify(labels, idx, x, cfg)[0]["full"][0] == 4
    x[:, FIELDS.index("template_support")] = 30
    assert classify(labels, idx, x, cfg)[0]["full"][0] == 1
    assert labels[0] == 4
    cfg["n"] = strong
    assert classify(labels, idx, x, cfg)[0]["full"][0] == 4


def test_screening_and_patient_separation():
    data = manifest()
    assert sorted(data["counts"], key=lambda k: (-data["counts"][k], k))[:120] == list(data["records"])
    assert data["records"].keys() == data["yield"].keys()
    assert fresh() == [
        k for k, r in data["yield"].items() if r["raw"] * 60 * r["fs"] < 10 * r["samples"]
    ]
    all_files = [*previous().values(), *data["records"].values()]
    assert len({r["dat"] for r in all_files}) == len(all_files)
    roles = split()
    assert roles == read("arr-frozen")["roles"]
    keys = sum(roles.values(), [])
    assert set(keys) == set(previous()) and len(keys) == len(set(keys))
    assert not set(keys).intersection(data["counts"])
    for role in ("train", "calibration"):
        with pytest.raises(ValueError):
            list(review(np.zeros(3000), 250, "icentia-" + roles[role][0]))


def test_reproduce_archived_summary():
    summary = read("arr-summary")
    assert sources() == summary["sources"]
    assert digest(REPORT / "arr-records.json") == summary["records"]
    rows = read("arr-records")
    assert set(rows["fresh"]) == set(fresh())
    assert set(rows["replay"]) == set(split()["replay"])
    rebuilt = report(rows)
    assert json.loads(json.dumps(rebuilt, default=lambda v: v.tolist())) == summary["groups"]
    for group in rows.values():
        for r in group.values():
            for t in ("36", "54"):
                m = r[t]
                for policy in ("full", "strict", "s_only", "confidence_only"):
                    delta = np.array(m[policy]["delta"])
                    assert (delta >= 0).all() and (delta.sum(1) <= np.array(m["before"])[:, 4]).all()
                    assert (delta.sum(0) + m[policy]["unknown"] <= np.asarray(m[policy]["calls"])).all()


def test_challenge_controls():
    archive = read("arr-controls")
    assert all(digest(Path(k)) == v for k, v in archive["sources"].items())
    assert len(archive["records"]) == 4
    for row in archive["records"].values():
        for t in ("36", "54"):
            a, b = (np.array(row[t][k]) for k in ("before", "after"))
            np.testing.assert_array_equal(a.sum(1), b.sum(1))
            np.testing.assert_array_equal(a[:, [2, 3, 5, 6]], b[:, [2, 3, 5, 6]])


def test_stability_veto_and_prolonged_return():
    model = dict(bias=9.0, trees=[], slope=1.0, offset=0.0)
    cfg = dict(fields=FIELDS, s=model, n=dict(model, bias=-2.0))
    x = np.zeros((4, len(FIELDS)))
    for k, v in dict(
        previous=1,
        following=1,
        pre=0.78,
        post=1.3,
        pre_raw=0.78,
        post_raw=1.3,
        sum=2.08,
        local_similarity=0.999,
        similarity=0.999,
        slope_similarity=0.99,
        template_support=40,
        call_s=1,
    ).items():
        x[:, FIELDS.index(k)] = v
    x[1, FIELDS.index("previous")] = 1.4
    x[2, FIELDS.index("pre_raw")] = 0.3
    x[3, FIELDS.index("post_raw")] = 0.7
    labels = np.array([0, 4, 4, 4, 4, 2])
    out, _, _ = stable(labels, np.arange(1, 5), x, cfg)
    np.testing.assert_array_equal(out["first"], labels)
    np.testing.assert_array_equal(out["stable"], [0, 1, 4, 4, 4, 2])


def test_repeat_archive_and_disjoint_screen():
    from scripts.arr_followup import report as rebuild, sources as inputs, groups
    from scripts.arr_repeat import cohort

    data = cohort()
    assert sorted(data["counts"], key=lambda k: (-data["counts"][k], k))[:60] == list(data["records"])
    assert set(data["yield"]) == set(data["records"])
    assert not set(data["counts"]).intersection(set(manifest()["counts"]) | set(previous()))
    all_files = [*previous().values(), *manifest()["records"].values(), *data["records"].values()]
    assert len({r["dat"] for r in all_files}) == len(all_files)
    followup = read("arr-followup")
    assert inputs() == followup["sources"]
    assert {k: list(r) for k, r in followup["records"].items()} == groups()
    assert (
        json.loads(json.dumps(rebuild(followup["records"]), default=lambda v: v.tolist()))
        == followup["groups"]
    )
    original = read("arr-records")
    for role, rows in followup["records"].items():
        for key, row in rows.items():
            for t in ("36", "54"):
                r = row[t]
                if role != "confirmation":
                    assert r["first"] == original[role][key][t]["full"]
                np.testing.assert_array_equal(
                    np.array(r["first"]["delta"])[:, 0], np.array(r["stable"]["delta"])[:, 0]
                )
