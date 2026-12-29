"""Check patient weighting, calibration isolation and paired research results."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.pbd_cache import group, held_hours, EXCLUDE
from scripts.pbd_extra import FIRST, SECOND, THIRD, FILE
from scripts.pbd_report import report
from scripts.pbd_review import audit
from scripts.pbd_risk import run
from scripts.pbd_train import protocol
from scripts.verify_assets import digest
from src.pbd import objective, metric, margins, scores, lopo, limits, apply
from src.pbd_guard import guarded
from src.encoder_features import COLUMNS


def test_robust_metric_patient_replication_and_dro_gradient():
    risk = np.array([0.3, 0.4, 1.1])
    v, w = objective(risk, "full")
    assert risk.mean() < v < risk.max() and w.argmax() == 2
    for direction, expected in zip(np.eye(3), w, strict=True):
        assert (objective(risk + 1e-7 * direction, "full")[0] - v) / 1e-7 == pytest.approx(
            expected, abs=1e-6
        )
    x = np.random.default_rng(42).normal(size=(42, 8))
    y = np.arange(len(x)) % 3
    u = np.arange(len(x)) // 6
    base = metric(x, y, u, "full")
    ix = np.r_[np.arange(len(x)), np.flatnonzero(u == 1)]
    other = metric(x[ix], y[ix], 9 - u[ix], "full")
    np.testing.assert_allclose(margins(x, base), margins(x, other), atol=1e-7)
    with pytest.raises(ValueError):
        metric(x, np.where((u > 0) & (y == 1), 2, y), u, "full")


def test_lopo_never_uses_own_calibration_labels():
    a = np.random.default_rng(4).normal(size=(24, 5))
    u = np.repeat(["a", "b", "c", "d"], 6)
    y = np.arange(len(a)) % 2
    models, q = lopo(a, y, u)
    _, changed = lopo(a, np.where(u == "a", 1 - y, y), u)
    np.testing.assert_array_equal(q[u == "a"], changed[u == "a"])
    np.testing.assert_allclose(scores(a, u, models), q)
    assert not np.allclose(q, changed)
    assert np.isfinite(scores(a, np.repeat("new", len(u)), models)).all()


def test_veto_and_limits():
    a = dict(
        x=np.zeros((2, len(COLUMNS))),
        prob=np.array([0.7, 0.7]),
        vote=np.ones((2, 4)),
        m=np.zeros((2, 3, 2)),
        prior=np.array([0, 2, 2, 3]),
        idx=np.array([1, 2]),
        keep=np.ones(4, bool),
    )
    r = np.array([1, 3])
    q = np.array([0.82, 0.9])
    limit = limits(np.array([0.8, 0.7]), r, np.array([2, 0]))
    q[0] = limit[1]
    assert apply(a, q, r, limit)[0].tolist() == [0, 2, 1, 3]
    assert guarded(a, q, r, np.ones((2, 2)), limit)[0].tolist() == a["prior"].tolist()
    with pytest.raises(ValueError):
        guarded(a, q, r, np.full((2, 2), np.nan), limit)
    a["keep"][1] = False
    with pytest.raises(ValueError):
        guarded(a, q, r, np.ones((2, 2)), limit)


def test_frozen_partitions_and_temporal_intervals():
    cfg = read("pbd-frozen")
    split = protocol()
    assert cfg["protocol"] == split
    ids = split["fit"] + split["calibration"] + split["held"] + ["svdb-852"]
    assert len(set(ids)) == len(ids) == 401 and EXCLUDE in split["held"]
    for head in cfg["models"].values():
        assert set(head["folds"]) <= set(split["calibration"])
        assert set(head["metric"]["training"]["weights"]) <= set(split["fit"])
    for key in ("fit", "calibration"):
        with pytest.raises(ValueError, match="Patient used"):
            list(audit({}, split[key][0]))
    past = [json.loads(path.read_text()) for path in (FIRST, SECOND, THIRD)]
    rows = json.loads(FILE.read_text())
    assert len(rows) == len(held_hours()) == 70
    assert {group(item) for item in held_hours()} <= set(split["held"])
    seen = set()
    for r in rows.values():
        key = r["db"] + "-" + r["key"]
        assert r["start"] >= 6 * r["size"] and r["start"] % r["size"] == 0
        assert (key, r["start"]) not in seen
        seen.add((key, r["start"]))
        for old in past:
            assert r["size"] == old[key]["size"] and abs(old[key]["start"] - r["start"]) >= r["size"]


def test_paired_results_and_concentration():
    saved = read("pbd-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = report(read("pbd-records"))
    assert json.loads(json.dumps(groups, default=lambda v: v.tolist())) == saved["groups"]
    for data in groups.values():
        for row in data.values():
            new = row["full"]
            assert new["wrong"] == new["lost_v"] == new["regressions"] == new["window_regressions"] == 0
            assert row["before"]["V"]["recall"] == new["V"]["recall"]
            for key in ("N", "F"):
                assert row["before"][key] == new[key]
    for t in ("36", "54"):
        held = groups["independent"][t]
        assert held["locked"]["wrong"] > 0
        assert held["full"]["correct"] == 20 and held["full"]["helped"] == 4
        assert groups["refit"][t]["full"]["correct"] == 2
        assert groups["independent_no_s3077"][t]["full"]["correct"] == 12
        assert groups["reserved"][t]["full"]["correct"] == 0
        assert groups["target"][t]["full"]["correct"] == 1
        counts = held["recovered_since_mar"]
        assert counts["by_patient"][EXCLUDE] == [30, 8]
        assert counts["combined"] == 51 and len(counts["by_patient"]) == 5


def test_patient_bootstrap_matches_pooled_scores():
    risk = read("pbd-risk")
    for path, sha in risk["sources"].items():
        assert digest(Path(path)) == sha
    result = run(read("pbd-records"))
    assert json.loads(json.dumps(result, default=lambda v: v.tolist())) == risk["groups"]
    summary = read("pbd-summary")["groups"]
    for key in ("independent", "ltstdb_all", "reserved", "refit"):
        row = summary[key]["36"]
        assert result[key]["patients"] == row["with_candidates"]
        for score in ("nll", "brier"):
            for mode, value in result[key][score].items():
                assert value["mean"] == pytest.approx(row["patient_mean"][mode][score])
                assert value["worst"] >= value["mean"]
