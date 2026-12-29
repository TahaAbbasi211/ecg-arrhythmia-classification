"""Audit disjoint splits, specialist prediction and selective review routing."""

import json
from pathlib import Path
import numpy as np
import pytest

from scripts.dro_report import read
from scripts.sme_report import report
from scripts.verify_assets import digest
from scripts.sme_mgh import manifest
from scripts.sme_train import protocol
from scripts.sme_review import audit, decide_record
from src.sme import features, fit_experts, predict, probabilities, calibrate, weights
from src.sme_policy import select, route, evaluate


def grid(n):
    a = dict(
        p=np.arange(n) * 300,
        keep=np.ones(n, bool),
        prior=np.full(n, 2),
        idx=np.arange(n),
        x=np.zeros((n, 65)),
        v=np.zeros((n, 8)),
        route=np.zeros(n, int),
    )
    for k in ("mixed", "encoder", "p0", "adaptive", "spread", "support", "flat", "bayes", "local", "sd"):
        a[k] = np.full(n, 0.05)
    return a


def test_protocol_and_inference_exclusions():
    model = read("sme-frozen")
    split = protocol()
    assert model["protocol"] == split
    assert len(split["fresh"]) == len({r["hashes"]["dat"] for r in manifest().values()}) == 40
    assert len(split["held"]) == 222 and split["target"] == ["svdb-852"]
    assert set(model["risk"]["maxima"]) == set(split["risk"])
    assert model["risk"]["limit"] == max(model["risk"]["maxima"].values())
    for name in [split[k][0] for k in ("fit", "calibration", "risk")] + ["mghdb-mgh229"]:
        with pytest.raises(ValueError, match="Patient used"):
            list(audit(None, None, name))


def test_tree_export_and_group_cap():
    z = np.random.default_rng(42).normal(size=(180, 81)).astype(np.float32)
    y = (z[:, 0] + z[:, 29] > 0).astype(int)
    u = np.repeat(["a", "b", "c"], [144, 18, 18])
    assert weights(u).sum() == pytest.approx(164)
    models = fit_experts(z, y, u)
    assert len(models) == 3
    for m in models:
        assert np.isfinite(predict(z, m)).all()


def test_calibration_and_unknown_source_fallback():
    z = np.tile(np.arange(-2, 3)[:, None], (6, 3))
    u = np.repeat(["a", "b", "c"], 10)
    db = np.repeat(["d", "e"], 15)
    c = calibrate(z, (db == "d").astype(int), u, db)
    assert np.all(c["d"]["offset"] > c["e"]["offset"])
    model = read("sme-frozen")
    p = probabilities(features(grid(3)), np.repeat("new", 3), model)
    np.testing.assert_allclose(p[:, 3], p[:, 5])
    assert (p[:, 3] >= p[:, :3].min(1)).all() and (p[:, 3] <= p[:, :3].max(1)).all()


def test_rank_limits_and_ties():
    score = np.array([0.5, 0.9, 0.9, 0.8])
    ok = np.array([True, True, True, False])
    assert select(score, ok, 1).tolist() == [False, True, False, False]
    assert not select(score, ok, 0).any()
    with pytest.raises(ValueError):
        select(score, ok, -1)
    score[0] = np.nan
    with pytest.raises(ValueError):
        select(score, ok)


def test_disjoint_routes_and_equal_review_budget():
    a = grid(9)
    p = np.tile([0.65, 0.65, 0.65, 0.65, 0.0, 0.65], (9, 1))
    a["route"][0] = 3
    a["v"][0, [1, 4, 6]] = [0.7, 0.7, 60]
    a["support"][:2] = 0.8
    a["x"][0, [29, 51]] = [0.25, 0.25]
    p[1] = [0.95, 0.95, 0.95, 0.95, 0.0, 0.95]
    a["v"][1, [1, 4]] = 0.5
    flags, _, simple = route(a, p, 0.8)
    assert flags[:2].tolist() == [2, 1]
    assert np.sum(flags == 3) == simple.sum() == 5
    assert not simple[:2].any()
    p[1, 3] = np.nan
    with pytest.raises(ValueError):
        route(a, p, 0.8)


def test_review_does_not_change_decisions_or_use_labels():
    model = read("sme-frozen")
    a = grid(2)
    a["route"][0] = 3
    rows = list(decide_record(a, "svdb-a", model))
    assert rows[0][-3:] == ("S", "review", "V")
    a["y"] = np.array([2, 1])
    assert rows == list(decide_record(a, "svdb-b", model))
    assert not list(decide_record(grid(0), "svdb-a", model))
    a["prior"][1] = 0
    with pytest.raises(ValueError):
        evaluate(a, "svdb-a", model)
    a["x"][0, 0] = np.nan
    with pytest.raises(ValueError):
        features(a)


def test_paired_results_and_fixed_budget():
    saved = read("sme-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    archive = read("sme-records")
    groups = report(archive)
    assert json.loads(json.dumps(groups, default=lambda v: v.tolist())) == saved["groups"]
    assert sorted(saved["excluded"]) == ["mgh074", "mgh246"]
    for rows in archive.values():
        for window in rows.values():
            for r in window.values():
                n = sum(r["review"]) + r.get("review_outside", 0)
                assert n == sum(r["rank_only"]) + r.get("rank_only_outside", 0)
                assert n <= 5 and n + sum(r["full"]) + r.get("full_outside", 0) <= r["candidates"]
    for t in ("36", "54"):
        assert groups["fresh"][t]["subjects"] == 38
        assert groups["without_j"][t]["subjects"] == 37
        assert groups["target"][t]["full"]["s_as_v"] == 36
        assert groups["target"][t]["consensus"]["s_as_v"] == 40
        assert groups["held"][t]["full"]["correct"] == 8
        assert groups["fresh"][t]["full"]["correct"] == 0
        for data in groups.values():
            r = data[t]
            auto = r["full"]
            assert auto["wrong"] == auto["regressions"] == auto["window_regressions"] == 0
            assert auto["V"]["recall"] == r["before"]["V"]["recall"]
            for name in ("N", "F"):
                assert auto[name] == r["before"][name]
    fresh = groups["fresh"]["36"]
    assert fresh["with_errors"] == 16 and fresh["review"]["helped"] == 12
    assert fresh["rank_only"]["helped"] == 11
    assert fresh["review"]["correct"] == fresh["rank_only"]["correct"] == 39
    for name, r in saved["reliability"].items():
        assert sum(r["counts"]) == groups[name]["36"]["candidates"]
        for mode, arr in r["patient_metrics"].items():
            brier, bias, ece = np.array(arr).T
            summary = r["scores"][mode]
            assert summary["brier"] == pytest.approx(brier.mean())
            assert summary["mean_patient_ece"] == pytest.approx(ece.mean())
            assert summary["mean_abs_bias"] == pytest.approx(np.abs(bias).mean())
