"""Cross-patient retrieval invariants and paired replay of the archived counts."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.cpr_freeze import protocol
from scripts.cpr_report import report
from scripts.cpr_review import audit, ranks
from scripts.cpr_transfer import fold, summarize
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.cpr import distances, evidence, probability, make_bank
from src.cpr_guard import guarded
from src.encoder_features import COLUMNS, DIM


def test_one_neighbor_per_donor_and_leave_query_out():
    group = dict(
        people=["a", "b", "c", "d"],
        keys=[[0], [0], [0], [2], [4], [9]],
        starts=[0, 3, 4, 5],
        means=[[0], [2], [4], [9]],
    )
    bank = dict(classes=[group] * 3)
    result = distances(np.zeros((2, 1)), np.array(["a", "outside"]), bank)
    np.testing.assert_allclose(result[0], 5)
    np.testing.assert_allclose(result[1], 2)


def test_empty_grid_and_invalid_features():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, len(COLUMNS) + DIM))
    u = np.tile(["a", "b", "c", "d"], 3)
    y = np.repeat(np.arange(3), 4)
    bank = make_bank(x, y, u)
    h = evidence(x, np.zeros(len(y)), u, bank)
    assert h.shape == (12, 5) and np.isfinite(h).all()
    assert evidence(x[:0], np.empty(0), u[:0], bank).shape == (0, 5)
    with pytest.raises(ValueError):
        make_bank(x[:-1], y[:-1], u[:-1])
    x[0, 0] = np.inf
    with pytest.raises(ValueError):
        evidence(x, np.zeros(len(y)), u, bank)


def test_unseen_source_blends_without_labels():
    h = np.zeros((4, 5))
    cfg = dict(
        models=dict(svdb=[0, 0, 0, 0, 0, 2], **{"global": [0] * 6}),
        centers=dict(svdb=np.zeros(5)),
        scale=np.ones(5),
    )
    unseen = probability(h, "full", cfg, "ltstdb")
    assert np.all(unseen > 0.5) and np.all(unseen < probability(h, "full", cfg, "svdb"))
    assert ranks(np.array([0.1, 0.7, 0.7])).tolist() == [3, 1, 2]


def test_guard_changes_only_retained_v_with_two_supporting_margins():
    x = np.zeros((2, len(COLUMNS) + DIM))
    for k, value in dict(width=1, s_local=0.1, v_ssl_nearest=0.6).items():
        x[:, COLUMNS.index(k)] = value
    h = np.ones((2, 5))
    h[1, 1] = 0.03
    prior = np.array([0, 2, 2, 3, 1])
    keep = np.ones(5, bool)
    result, r = guarded(prior, keep, np.array([1, 2]), x, h, np.full(2, 0.9))
    assert result.tolist() == [0, 1, 2, 3, 1] and r.tolist() == [3, 0]
    assert prior[1] == 2
    keep[1] = False
    with pytest.raises(ValueError):
        guarded(prior, keep, np.array([1, 2]), x, h, np.full(2, 0.9))


def test_bank_and_calibration_exclude_all_test_patients():
    cfg = read("cpr-frozen")
    assert cfg["protocol"] == protocol()
    g = cfg["protocol"]["groups"]
    donors = set()
    for c in cfg["bank"]["classes"]:
        donors.update(c["people"])
        assert len(set(c["people"])) == len(c["means"]) == len(c["starts"])
        assert max(np.diff([*c["starts"], len(c["keys"])])) <= 12
    assert len(donors) == 58 and donors <= set(g["fit"])
    assert "svdb-852" not in donors and "ltstdb" not in cfg["heads"]["full"]["models"]
    for part in ("fit", "calibrate"):
        with pytest.raises(ValueError):
            list(audit({}, g[part][0]))


def test_held_out_outcomes_cannot_influence_mixture_or_cutoff():
    rng = np.random.default_rng(9)
    values = rng.uniform(size=(15, 5))
    u = np.repeat(["a", "b", "c"], 5)
    y = np.arange(15) % 3
    a = fold(values, y, u, np.ones(len(y), bool), "a")
    y[u == "a"] = 1
    b = fold(values, y, u, np.ones(len(y), bool), "a")
    np.testing.assert_allclose(a["weights"], b["weights"])
    assert a["limit"] == b["limit"] and a["train"] == ["b", "c"]


def test_reproduce_both_tolerances_and_zero_regressions():
    saved = read("cpr-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = report(read("cpr-records"))
    assert json.loads(json.dumps(groups, default=lambda v: v.tolist())) == saved["groups"]
    for cohort in groups.values():
        for r in cohort.values():
            new = r["full"]
            assert new["wrong"] == new["lost_v"] == new["outside"] == 0
            assert new["regressions"] == new["window_regressions"] == 0
            assert new["N"] == r["before"]["N"] and new["F"] == r["before"]["F"]
            assert new["V"]["recall"] == r["before"]["V"]["recall"]
    for t in ("36", "54"):
        a = groups["target"][t]
        assert a["before"]["s_as_v"] == 60 and a["full"]["s_as_v"] == 56
        assert a["initial"]["wrong"] == 3 and a["repeated"]["correct"] == 2
        assert groups["all_windows"][t]["windows"] == 1244
        assert groups["independent"][t]["full"]["correct"] == 2
        assert groups["replication"][t]["full"]["correct"] == 0
        assert groups["svdb_test"][t]["full"]["correct"] == 0


def test_transfer_keeps_all_windows_of_one_patient_together():
    r = read("cpr-transfer")
    for path, sha in r["sources"].items():
        assert digest(Path(path)) == sha
    for name, g in r["groups"].items():
        a = g["folds"]
        assert len(a) == (12 if name == "svdb" else 19)
        for patient, fold_data in a.items():
            assert set(fold_data["train"]) == set(a) - {patient}
            assert sum(fold_data["weights"]) == pytest.approx(1)
        assert json.loads(json.dumps(summarize(a), default=lambda v: v.tolist())) == g["summary"]
    assert r["groups"]["svdb"]["summary"]["scores"]["adaptive"]["hits"] == [3, 13, 21]
    assert r["groups"]["ltstdb"]["summary"]["scores"]["full"]["hits"] == [6, 19, 28]
