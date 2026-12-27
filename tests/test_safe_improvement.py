import json
import numpy as np
import pytest

from scripts.dro_report import read
from scripts.sp_report import FAMILY, ceiling, evaluate, patient_test, upper
from scripts.sp_freeze import constrain, protocol
from scripts.sp_trace import NEW, records_for
from scripts.gs_trace import paired
from scripts.rd_report import cohort
from scripts.sp_fetch import FILE
from scripts.rs_fetch import FILE_NEW, used
from scripts.verify_assets import digest
from src.research import REPORT
from src.safe_improvement import counterfactual, improve


def test_loss_sign_and_stress():
    prior = np.array([[0.9, 0.05, 0.05], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    risk = counterfactual(prior, 10.0, 2.0)
    np.testing.assert_allclose(risk, [-0.15 / 1.45, 1.0, -2.0, -1.0])
    assert (counterfactual(prior, 20.0, 2.0) <= risk).all()
    with pytest.raises(ValueError):
        counterfactual(prior, 0.0, 1.0)


def test_control_includes_every_historical_non_v():
    data = constrain(
        np.array([0.5, 0.4, 0.3, 0.2]),
        np.array([2, 0, 3, 2]),
        np.array([2, 3, 4, 5]),
        np.array([1, 0, 2, 1]),
    )
    assert data["threshold"] > 0.4 and data["retained"] == 2
    assert data["screened_deficits"] == 1 and data["unconstrained_bad"] == 7


def test_post_review_scope_and_batched_isolation():
    g = next(iter(records_for(NEW)[0].values()))[0]
    parent = read("gs-frozen")["model"]
    model = read("sp-frozen")["model"]
    model["threshold"] = -3.0
    parent["cold"]["cutoffs"] = dict.fromkeys(parent["cutoffs"], 1.0)
    g["base"][:3] = [2, 0, 2]
    nodes = [0, 1, 0, 2, 0, 0]
    r = improve(
        g,
        nodes,
        [3] * 6,
        [-1, -1, -1, -1, 3, -1],
        [1, 1, 1, 1, 1, 0],
        parent,
        model,
        np.array([0, 1, 2, 2, 3, 4]),
    )
    assert r["additional"].tolist() == [True, False, False, False, False, False]


def test_simultaneous_upper_limits():
    alpha = 0.05 / FAMILY
    u = upper(np.array([0, 1, 256]), 256, alpha)
    assert u[0] == pytest.approx(1 - alpha ** (1 / 256))
    assert u[0] < u[1] < u[2] == 1
    with pytest.raises(ValueError):
        upper(np.array([-1]), 256, alpha)


def test_one_trial_per_scenario_cluster_and_missing_support():
    cm = np.zeros((2, 6, 7), int)
    cm[0, 2, 2] = 5
    ref = np.zeros((9, 256, 2, 7), int)
    new = ref.copy()
    new[:, 0, 0, 5:7] = 1
    new[:, 0, 0, 3] = 1
    test = patient_test(cm, ref, new, protocol())
    assert test["joint"].tolist() == [1, 0]
    assert not test["strict"].any()
    assert test["supported"].tolist() == [True, False]
    assert patient_test(cm, ref, ref, protocol())["strict"].tolist() == [True, False]


def test_veto_ceiling_preserves_unreachable_f():
    cm = np.zeros((1, 6, 7), int)
    cm[0, 2, 2] = cm[0, 3, 2] = 1
    ref = np.zeros((1, 1, 1, 7), int)
    ref[..., 2] = ref[..., 6] = 1
    anchor = np.zeros_like(ref)
    anchor[..., 3] = anchor[..., 5] = anchor[..., 6] = 1
    assert all(v == 1 for v in ceiling(cm, anchor, ref).values())


def test_independent_tie_stream_chunking():
    data = cohort("ltdb")
    t = paired(data, 32, 2, 20, 0, 2, random_ties=True)
    np.testing.assert_array_equal(t[:, :, 1:], paired(data, 32, 2, 20, 1, 2, random_ties=True))
    rows = evaluate(data[2], t, read("sp-frozen")["model"], read("gs-frozen")["model"])
    np.testing.assert_array_equal(rows["safe"][..., :2], rows["symmetric"][..., :2])
    assert (rows["safe"][..., 5] <= rows["group_safe"][..., 5]).all()


def test_holdout_integrity():
    ids = set(json.loads(FILE.read_text()))
    assert not ids & (used() | set(json.loads(FILE_NEW.read_text())))
    records, cm = records_for(NEW)
    assert set(records) == ids and len(ids) == 28
    assert cm[:, 3].sum() == 0 and (cm[:, 2].sum(1) > 0).sum() == 21


def test_audit_and_failed_release_gate():
    r = read("sp-summary")
    assert r["frozen"] == digest(REPORT / "sp-frozen.json")
    assert r["details"] == digest(REPORT / "sp-records.json")
    cfg = read("sp-frozen")["protocol"]
    assert cfg == protocol()
    archive = read("sp-records")["cohorts"]
    assert sum(len(v["ids"]) for v in archive.values()) * 2 == FAMILY
    for db, cohort_result in r["cohorts"].items():
        sums = archive[db]["sums"]
        diff = np.array(sums["symmetric"]) - np.array(sums["safe"])
        assert (diff[..., [0, 1, 2, 4]] == 0).all()
        assert (diff[..., 5] >= 0).all() and (diff[..., [3, 6]] == diff[..., [5]]).all()
        assert not cohort_result["accepted"]
        for ref in cfg["references"]:
            test = archive[db]["tests"][ref]
            bounds = upper(np.asarray(test["joint"]), cfg["draws"], cfg["alpha"] / FAMILY)
            np.testing.assert_allclose(bounds, test["upper"])
            assert sum(test["strict"]) == cohort_result["comparisons"][ref]["safe"]["ni"]["strict"]
