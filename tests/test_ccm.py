"""Cross-check memory isolation, class calibration and the risk-vetoed CSV."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.ccm_report import report
from scripts.ccm_followup import report as followup
from scripts.ccm_review import audit, decide_record
from scripts.ccm_train import protocol
from scripts.verify_assets import digest
from src.ccm_memory import memory
from src.ccm import risks, limits, LABELS, calibrate, fit, logits, posterior, KEEP, CHANGE
from src.ccm_policy import evaluate, gates
from src.ccm_guard import guarded


def test_memory_excludes_self_and_resets():
    x = np.zeros((4, 65))
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    accepted = np.array([True, False, False, False])
    bank = memory(x, scores, accepted)
    assert bank[0, 7] == 0 and (bank[1:, 7] == 1).all()
    scores[0] = 1.0
    accepted[0] = False
    second = memory(x, scores, accepted)
    np.testing.assert_array_equal(second[0], bank[0])
    assert not second[:, 7].any()
    assert not memory(x[:1], scores[:1], accepted[:1]).any()
    assert memory(x[:0], scores[:0], accepted[:0]).shape == (0, 12)
    scores[1] = np.inf
    with pytest.raises(ValueError):
        memory(x, scores, accepted)


def test_class_calibration_probabilities():
    z = np.random.default_rng(42).normal(size=(120, 6))
    y = np.tile(np.arange(6), 20)
    u = np.repeat(["a", "b", "c", "d", "e", "f"], 20)
    model = fit(z[:60], y[:60], u[:60])
    model.update(calibrate(logits(z[60:], model), y[60:], u[60:]))
    p, raw = posterior(z, model)
    for arr in (p, raw):
        assert (arr > 0).all()
        np.testing.assert_allclose(arr.sum(1), 1)
    assert (model["slope"] > 0).all()
    with pytest.raises(ValueError):
        fit(z, y * 0, u)


def test_costs_and_group_maxima():
    stay, change = risks(np.eye(6))
    np.testing.assert_array_equal(stay - change, [-1, 1, -4, -2, -1, -1])
    with pytest.raises(ValueError):
        risks(np.ones((2, 6)))
    u = np.array(["a", "a", "b"])
    benefit = np.array([0.8, 0.9, 0.1])
    y = np.array([2, 1, 1])
    result = limits(benefit, y, u, ["a", "b", "c"])
    assert result == dict(maxima=dict(a=0.8, b=0.0, c=0.0), limit=0.8)
    with pytest.raises(ValueError):
        limits(benefit, y, u, ["a"])


def grid(n):
    a = dict(
        p=np.arange(n) * 300,
        keep=np.ones(n, bool),
        idx=np.arange(n),
        prior=np.full(n, 2),
        v=np.zeros((n, 8)),
        x=np.zeros((n, 65)),
        bank=np.zeros((n, 12)),
    )
    for k in (
        "mixture",
        "morphology",
        "rhythm",
        "fusion",
        "mixed",
        "flat",
        "bayes",
        "encoder",
        "support",
        "sd",
        "spread",
    ):
        a[k] = np.full(n, 0.05)
    return a


def test_conflict_never_changes_primary_action():
    a = grid(1)
    a["x"][0, :2] = [0.62, 1.30]
    a["bank"][0, 7] = 0.65
    a["v"][0, 6:] = [72, 10]
    cfg = read("ccm-frozen")
    row = list(decide_record(a, "svdb-a", cfg))[0]
    assert len(row) == 18 and row[-3:] == ("conflict", "S", "V")
    a["y"] = np.array([2])
    assert row == list(decide_record(a, "svdb-b", cfg))[0]
    assert not list(decide_record(grid(0), "svdb-a", cfg))
    a["prior"][0] = 0
    with pytest.raises(ValueError):
        evaluate(a, "svdb-a", cfg)


def test_veto_and_density_thresholds():
    a = grid(3)
    a["bank"][:, 2] = [0.6, 0.6, 0.1]
    p = np.zeros((3, 6))
    p[:, 1] = [1, 0.98, 1]
    p[1, 2] = 0.02
    stay, change = risks(p)
    auto, _ = gates(a, p, stay - change, 0.85)
    assert auto.tolist() == [True, False, False]
    with pytest.raises(ValueError):
        gates(a, p, stay - change, np.nan)


def test_dense_repeats_need_additional_support():
    a = grid(4)
    a["bank"][:, 2] = [0.9, 0.9, 0.4, 0.4]
    a["support"][1] = 0.7
    a["x"][:, 58] = 0.6
    p = np.zeros((4, 6))
    p[:, 1] = [1.0, 1.0, 0.85, 0.85]
    p[2, 0] = 0.15
    p[3, 2] = 0.15
    stay, change = risks(p)
    auto, _ = guarded(a, dict(probabilities=p, benefit=stay - change), 0.95)
    assert auto.tolist() == [False, True, True, False]


def test_frozen_protocol():
    cfg = read("ccm-frozen")
    split = protocol()
    assert cfg["protocol"] == split and cfg["labels"] == list(LABELS)
    assert [len(split[k]) for k in ("held", "replay", "fresh")] == [222, 38, 40]
    for model in cfg["models"].values():
        assert set(model["risk"]["maxima"]) == set(split["risk"])
        assert model["risk"]["limit"] == max(model["risk"]["maxima"].values())
    for name in [split[k][0] for k in ("fit", "calibration", "risk")] + ["mghdb-mgh229"]:
        with pytest.raises(ValueError, match="Patient used"):
            list(audit(None, None, name))


def test_paired_risks_and_class_reliability():
    saved = read("ccm-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = report(read("ccm-records"))
    assert json.loads(json.dumps(groups, default=lambda v: v.tolist())) == saved["groups"]
    for key, rows in groups.items():
        for t, r in rows.items():
            for mode in ("full", "initial", "override", "positive"):
                result = r[mode]
                labels = result["moves"].copy()
                labels[5] += result["outside"]
                assert result["observed_saving"] == labels @ (KEEP - CHANGE)
            assert r["full"]["expected_saving"] >= 0
            if key == "target":
                assert r["full"]["s_as_v"] == 36 and r["override"]["s_as_v"] == 33
                assert r["override"]["expected_saving"] < 0
    for name, data in saved["reliability"].items():
        assert data["candidates"] == groups[name]["36"]["candidates"]
        for mode, classes in data["classes"].items():
            assert sum(v["support"] for v in classes.values()) == data["candidates"]
            assert classes["S"]["brier"] == pytest.approx(data["scores"][mode]["brier"])
            assert classes["S"]["ece"] == pytest.approx(data["scores"][mode]["mean_patient_ece"])


def test_followup_preserves_failed_trial():
    saved = read("ccm-followup")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = followup(read("ccm-followup-records"))
    assert json.loads(json.dumps(groups, default=lambda v: v.tolist())) == saved["groups"]
    for t in ("36", "54"):
        third = groups["third"][t]
        assert third["original"]["moves"].tolist() == [4, 0, 0, 0, 0, 0]
        assert third["original"]["observed_saving"] == -4
        assert third["original"]["expected_saving"] > 0
        assert third["full"]["correct"] == 1
        assert groups["replay"][t]["full"]["correct"] == 7
        assert groups["fresh"][t]["subjects"] == 30
        assert groups["fresh"][t]["with_errors"] == 2
        assert groups["fresh"][t]["full"]["s_as_v"] == 3
        assert groups["target"][t]["override"]["s_as_v"] == 33
        assert groups["target"][t]["full"]["s_as_v"] == 36
        for rows in groups.values():
            r = rows[t]
            for mode in ("full", "override"):
                new = r[mode]
                assert (
                    new["wrong"] == new["lost_v"] == new["regressions"] == new["window_regressions"] == 0
                )
                assert new["V"]["recall"] == r["before"]["V"]["recall"]
                for name in ("N", "F"):
                    assert new[name] == r["before"][name]
