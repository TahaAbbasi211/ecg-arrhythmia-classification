"""Exercise patient uncertainty, abstention and independent waveform accounting."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.hba_coverage import stages
from scripts.hba_external import FILE, leads
from scripts.hba_report import cohorts, report
from scripts.hba_review import audit, decide_record
from scripts.hba_train import protocol
from scripts.verify_assets import digest
from src.hba import train, posterior, decisions
from src.hba_policy import evaluate


def test_repeated_beats_and_marginalization():
    x = np.random.default_rng(42).normal(size=(192, 10))
    people = np.repeat(["a-1", "a-2", "b-1"], 64)
    y = (x[:, 0] > 0).astype(int)
    model = train(x, y, people)
    idx = np.r_[np.arange(192), np.arange(64)]
    duplicate = train(x[idx], y[idx], people[idx])
    assert len(model["mean"]) == 12
    np.testing.assert_allclose(model["mean"], duplicate["mean"], atol=1e-6)
    np.testing.assert_allclose(model["covariance"], duplicate["covariance"], atol=1e-6)
    with pytest.raises(ValueError):
        train(x, y, np.repeat("one", 192))


def test_unseen_source_integrates_both_random_effects():
    x = np.zeros((1, 10))
    model = dict(hierarchical=True, mean=np.zeros(11), covariance=np.zeros((11, 11)), domains=["a"])
    q, sd, low = posterior(x, "a", model)
    q2, sd2, low2 = posterior(x, "new", model)
    assert q[0] == pytest.approx(0.5) and q2[0] == pytest.approx(0.5)
    assert 0 < sd[0] < sd2[0] and 0 < low2[0] < low[0] < 0.5


def fixture_grid(n):
    a = dict(
        p=np.arange(n) * 300,
        keep=np.ones(n, bool),
        prior=np.full(n, 2),
        idx=np.arange(n),
        x=np.zeros((n, 65)),
        v=np.zeros((n, 8)),
        mixed=np.full(n, 0.01),
        encoder=np.full(n, 0.02),
        p0=np.full(n, 0.01),
        adaptive=np.full(n, 0.01),
        spread=np.zeros(n),
        support=np.full(n, 0.9),
    )
    a["x"][:, 1] = 1.4
    a["v"][:, [1, 4, 6]] = [0.9, 0.9, 60]
    return a


def test_review_does_not_override_or_use_labels():
    a = fixture_grid(1)
    cfg = read("hba-frozen")
    policies, stats = evaluate(a, "svdb-a", cfg)
    assert policies["full"][0] == 2 and policies["reviewed"][0] == 1
    assert stats["route"][0] == 3
    assert list(decide_record(a, "svdb-a", cfg))[0][-3:] == ("S", "review", "V")
    a["y"] = np.array([1])
    assert evaluate(a, "svdb-b", cfg)[1]["bayes"][0] == stats["bayes"][0]
    assert evaluate(a, "mghdb-b", cfg)[1]["route"][0] == 0
    assert not list(decide_record(fixture_grid(0), "svdb-a", cfg))
    a["v"][0, 0] = np.nan
    with pytest.raises(ValueError):
        evaluate(a, "svdb-a", cfg)


def test_locked_both_cutoffs_are_strict():
    a = fixture_grid(3)
    s = dict(lower=np.array([0.5, 0.51, 0.51]), score=np.array([0.9, 0.8, 0.81]))
    assert decisions(a, s, 0.8)[0].tolist() == [2, 2, 1]
    a["keep"][1] = False
    with pytest.raises(ValueError):
        decisions(a, s, 0.8)


def test_roles_and_external_screen():
    split = protocol()
    cfg = read("hba-frozen")
    assert cfg["protocol"] == split and len(split["external"]) == 40
    assert cfg["models"]["hierarchical"]["patients"] == 40
    assert set(split["risk"]) == set(cfg["risk"]["maxima"])
    for key in ["fit", "calibration", "risk"]:
        with pytest.raises(ValueError, match="Patient used"):
            list(audit(None, None, split[key][0]))
    assert leads(["ECG lead I", "II", "No ECG"]) == [1, 0]
    with pytest.raises(ValueError):
        leads(["No ECG", "ECG LeadII", "No ECG"])
    cfg = json.loads(FILE.read_text())
    assert cfg["screened"] == 250 and not cfg["missing"]
    groups = cohorts()
    assert len(groups["external_S"]) == 27 and len(groups["external_V"]) == 10
    for name in ("external", "alternate"):
        assert (
            len({cfg["records"][k]["hashes"]["dat"] for d, k in groups[name]}) == len(groups[name]) == 37
        )
    assert set(groups["external"]) ^ set(groups["alternate"]) == {
        ("mghdb", "mgh040"),
        ("mghdb", "mgh229"),
    }


def test_paired_results_and_individual_scores():
    saved = read("hba-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = report(read("hba-records"))
    assert json.loads(json.dumps(groups, default=lambda v: v.tolist())) == saved["groups"]
    for key, data in saved["reliability"].items():
        assert sum(data["counts"]) == groups[key]["36"]["candidates"]
        for mode, metrics in data["patient_metrics"].items():
            stats = data["scores"][mode]
            brier, bias, ece = np.asarray(metrics).T
            assert np.mean(brier) == pytest.approx(stats["brier"])
            assert np.mean(np.abs(bias)) == pytest.approx(stats["mean_abs_bias"])
            assert np.mean(ece) == pytest.approx(stats["mean_patient_ece"])
    for t in ("36", "54"):
        target = groups["target"][t]
        assert target["full"]["s_as_v"] == 40
        assert target["reviewed"]["s_as_v"] == 35 and target["reviewed"]["wrong"] == 0
        assert groups["held"][t]["full"]["correct"] == 10
        assert groups["external"][t]["with_errors"] == 25
        for rows in groups.values():
            a = rows[t]
            auto = a["full"]
            assert auto["wrong"] == auto["regressions"] == auto["window_regressions"] == 0
            assert auto["V"]["recall"] == a["before"]["V"]["recall"]
            for name in ("N", "F"):
                assert auto[name] == a["before"][name]


def test_gate_coverage_and_external_abstention():
    saved = read("hba-coverage")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    records = read("hba-summary")["groups"]
    for k, data in saved["groups"].items():
        r = records[k]["36"]
        counts = {m: np.asarray(row["labels"]) for m, row in data.items()}
        assert counts["candidates"][1] == r["candidate_s"]
        assert data["candidates"]["with_s"] == r["with_candidate_s"]
        assert (counts["lower"] <= counts["point"]).all()
        assert (counts["locked"] <= counts["lower"]).all()
        np.testing.assert_array_equal(counts["locked"] + counts["extra"], r["full"]["moves"])
    ext = records["external"]["36"]
    assert ext["before"]["s_as_v"] == 695 and ext["candidate_s"] == 644
    assert ext["full"]["correct"] == 0 and ext["no_abstention"]["lost_v"] == 5
    cfg = read("hba-frozen")
    _, s = evaluate(fixture_grid(1), "svdb-a", cfg)
    assert stages(s, cfg["risk"]["limit"])["review"].all()
    s["route"][:] = 1
    with pytest.raises(ValueError):
        stages(s, cfg["risk"]["limit"])
