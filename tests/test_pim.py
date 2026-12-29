"""Checks for conditional alignment, independent prototypes and frozen ECG replay."""

from pathlib import Path
import json
import numpy as np
import pytest
from scripts.arr_cache import split
from scripts.dro_report import read
from scripts.pim_data import manifest, rank, prior
from scripts.pim_mine import centers
from scripts.pim_model import settings
from scripts.pim_patients import table
from scripts.pim_report import report, sources
from scripts.pim_review import review
from scripts.pim_train import group_weights, targets
from scripts.verify_assets import digest
from src.mvr import FIELDS
from src.pim import INPUTS, encode, retrieve
from src.pim_policy import evaluate, extend, verify, proposals
from src.research import REPORT


def test_group_dro_targets_high_loss_and_preserves_class_mass():
    prior = np.ones(6)
    tilt = np.zeros(6)
    cls = np.repeat(np.arange(3), 2)
    losses = np.array([3, 1, 1, 1, 0, 2])
    for _ in range(50):
        q = group_weights(losses, prior, cls, tilt)
    np.testing.assert_allclose(np.bincount(cls, weights=q), [0.6, 0.2, 0.2])
    assert q[0] > q[1] and q[2] == q[3] and q[4] < q[5]
    assert np.abs(tilt).max() <= 1.4
    np.testing.assert_equal(targets(np.array([0, 1, 2, 5])), [0, 1, 2, 0])


def test_relative_encoder_ignores_raw_amplitude_and_classifier_calls():
    x = np.zeros((2, len(FIELDS)))
    for field in ("call_s", "call_v", "call_n", "amplitude", "width", "clock", "slope"):
        assert field not in INPUTS
        x[0, FIELDS.index(field)] = 150
    cfg = settings()["model"]
    code, prob = encode(x, cfg)
    np.testing.assert_allclose(code[0], code[1])
    for c in "SV":
        assert prob[c][0] == prob[c][1] and 0 < prob[c][0] < 1
    x[1, 0] = np.inf
    with pytest.raises(ValueError):
        encode(x, cfg)
    with pytest.raises(ValueError):
        encode(x[:1], dict(cfg, inputs=INPUTS[::-1]))


def test_split_only_heterogeneous_prototypes():
    a = np.ones((16, 12))
    assert len(centers(a)) == 1 and not centers(a[:2])
    rows = centers(np.vstack([a, -a]))
    np.testing.assert_equal(sorted(v[0] for v in rows), [-1.0, 1.0])


def test_one_vote_per_patient_and_no_single_donor():
    h = np.array([[0.0, 0.0], [1.0, 1.0]])
    donors = {k: [[float(k), 0.0]] for k in range(6)}
    a = retrieve(h, donors)
    donors[0] *= 100
    np.testing.assert_allclose(a, retrieve(h, donors))
    with pytest.raises(ValueError):
        retrieve(h, {0: donors[0]})
    with pytest.raises(ValueError):
        retrieve(h, dict(donors, empty=[]))


def test_competing_prototype_veto():
    code = np.array([[1.0], [2.0], [3.0], [1.5]])
    bank = {c: {j: [[float(i)]] for j in range(5)} for i, c in enumerate("NSV", 1)}
    s, v = verify(
        code, bank, (np.array([True, True, False, True]), np.array([False, False, True, False]))
    )
    np.testing.assert_equal(s, [False, True, False, False])
    np.testing.assert_equal(v, [False, False, True, False])


def test_refined_call_is_never_reallocated():
    fixed = [np.arange(150) < 24, np.arange(150) >= 55]
    prob = dict(S=np.arange(150), V=np.arange(150))
    extra = [(np.arange(150) >= i) & (np.arange(150) < i + 10) for i in (24, 35)]
    s, v = extend(fixed, extra, prob)
    np.testing.assert_equal(s, fixed[0])
    assert (v[fixed[1]]).all() and v.sum() == 96 and v[44]
    a, b = extend([np.zeros(150, bool)] * 2, extra, prob)
    assert a.sum() == 4 and b.sum() == 8


def test_morphology_and_timing_must_agree():
    x = np.zeros((4, len(FIELDS)))
    for field, value in dict(
        anchors=60,
        call_v=1,
        pre=0.67,
        post=1.34,
        sum=2.01,
        relative_width=1.6,
        relative_slope=0.45,
        contrast=4,
    ).items():
        x[:, FIELDS.index(field)] = value
    x[1, FIELDS.index("sum")] = 2.15
    x[2, FIELDS.index("normal_shape")] = 0.92
    prob = dict(S=np.zeros(4), V=np.full(4, 0.85))
    fixed = (np.zeros(4, bool), np.arange(4) == 3)
    s, v = proposals(x, prob, prob, fixed)
    assert not s.any()
    np.testing.assert_equal(v, [True, False, False, False])


def test_empty_timeline_and_malformed_input():
    a = dict(
        p=np.array([200, 500]),
        base=np.array([0, 3]),
        q=np.empty(0, int),
        existing=np.empty(0, bool),
        x=np.empty((0, len(FIELDS))),
    )
    grids, _ = evaluate(a, settings())
    for p, pred in grids.values():
        np.testing.assert_equal(p, a["p"])
        np.testing.assert_equal(pred, a["base"])
    with pytest.raises(ValueError):
        evaluate(dict(a, q=np.array([100])), settings())


def test_no_development_patient_in_review():
    roles = split()
    donors = settings()["bank"]
    assert all(set(v) <= set(roles["train"]) for v in donors.values())
    for role in ("train", "calibration"):
        with pytest.raises(ValueError, match="Development participant"):
            list(review(np.zeros(50), 250, "icentia-" + roles[role][0]))


def test_f_controls_reproduce_prior_matrices():
    data = read("pim-controls")
    assert all(digest(Path(k)) == v for k, v in data["sources"].items())
    assert len(data["records"]) == 4
    for t in ("36", "54"):
        before, after = [
            sum(np.array(r[t][k]) for r in data["records"].values()) for k in ("refined", "adaptive")
        ]
        assert before[3].sum() == 134
        np.testing.assert_equal(before, after)


def test_held_selection_and_hashes():
    data = manifest()
    assert rank(data["counts"]) == data["arms"]
    assert list(data["arms"]) == list(data["records"])
    assert not set(prior()) & set(data["counts"])
    hashes = [r["dat"] for r in [*prior().values(), *data["records"].values()]]
    assert len(hashes) == len(set(hashes))
    assert set(data["records"]) == set(data["yield"])
    for row in data["yield"].values():
        assert row["sparse"] == (row["raw"] * 60 * row["fs"] < 10 * row["samples"])


def test_paired_results_and_role_separation():
    data = read("pim-results")
    assert table(data["records"]) == (REPORT / "pim-patients.csv").read_text()
    assert data["sources"] == sources()
    held = data["records"]["held"]
    assert set(held) == {k for k, r in manifest()["yield"].items() if r["sparse"]}
    previous = read("mvr-followup")["records"]
    old = {k: r for group in previous.values() for k, r in group.items()}
    assert set(data["records"]["development"]) == set(old)
    for name, rows in data["records"].items():
        assert json.loads(json.dumps(report(rows), default=lambda v: v.tolist())) == data["groups"][name]
        for k, r in rows.items():
            for t in ("36", "54"):
                if name == "development":
                    assert r[t]["refined"] == old[k][t]["refined"]
                prior_row = r[t]["refined"]
                current = r[t]["adaptive"]
                a, b = [np.array(row["cm"]) for row in (prior_row, current)]
                np.testing.assert_equal(a[:, [0, 3, 6]], b[:, [0, 3, 6]])
                np.testing.assert_equal(a[:4].sum(1), b[:4].sum(1))
                assert (a[:, 1:3] <= b[:, 1:3]).all()
                delta = np.array(current["calls"]) - prior_row["calls"]
                assert ((delta >= 0) & (delta <= [4, 8])).all()


def test_training_ablation_provenance():
    data = read("pim-ablation")
    assert all(digest(Path(k)) == v for k, v in data["sources"].items())
    assert set(data["results"]) == {"balanced", "dro", "alignment", "full"}
    for c in "SV":
        assert len({r[c]["patients"] for r in data["results"].values()}) == 1


def test_prior_challenge_does_not_reduce_concentration_by_dropping_beats():
    rows = read("pim-results")["records"]["development"]
    keys = read("mvr-followup")["records"]["repeat"]
    for t in ("36", "54"):
        previous, current = [
            {k: rows[k][t][name]["cm"][2][2] for k in keys} for name in ("refined", "adaptive")
        ]
        assert previous["p02173"] == 55 and sum(previous.values()) == 58
        assert all(current[k] >= previous[k] for k in keys)
        assert sum(v > 0 for v in current.values()) > sum(v > 0 for v in previous.values())
        assert max(current.values()) / sum(current.values()) < 55 / 58
        assert rows["p02008"][t]["adaptive"]["cm"][2][1] == rows["p02008"][t]["refined"]["cm"][2][1]


def test_timing_veto_keeps_refined_s_and_all_v(monkeypatch):
    from src import pim_timing

    q = np.arange(200, 1200, 200)
    x = np.zeros((5, len(FIELDS)))
    x[:, FIELDS.index("pre")] = [0.78, 0.75, 0.749, 0.76, 0.77]
    a = dict(q=q, x=x, p=q[1:2], base=np.array([4]), existing=np.arange(5) == 1)
    grids = dict(refined=(q[:2], np.array([1, 4])), adaptive=(q, np.array([1, 1, 1, 2, 1])))
    monkeypatch.setattr(pim_timing, "evaluate", lambda a, cfg: (grids, {}))
    result, _ = pim_timing.guarded(a, {})
    p, pred = result["adaptive"]
    np.testing.assert_equal(p, q[:4])
    np.testing.assert_equal(pred, [1, 4, 1, 2])


def test_confirmation_selection():
    from scripts.pim_confirm import cohort, rank as confirm_rank

    rows = cohort()
    assert confirm_rank(rows["counts"]) == list(rows["records"])
    assert not (set(prior()) | set(manifest()["counts"])) & set(rows["counts"])
    hashes = [
        v["dat"] for v in [*prior().values(), *manifest()["records"].values(), *rows["records"].values()]
    ]
    assert len(hashes) == len(set(hashes))
    assert set(rows["yield"]) == set(rows["records"])
    for r in rows["yield"].values():
        assert r["sparse"] == (r["raw"] * 60 * r["fs"] < 10 * r["samples"])


def test_guarded_results_and_no_v_changes():
    from scripts.pim_confirm import cohort
    from scripts.pim_followup import sources as follow_sources

    data = read("pim-followup")
    assert data["sources"] == follow_sources()
    assert table(data["records"]) == (REPORT / "pim-followup.csv").read_text()
    assert set(data["records"]["confirmation"]) == {
        k for k, r in cohort()["yield"].items() if r["sparse"]
    }
    original = read("pim-results")["records"]
    for name, rows in data["records"].items():
        assert json.loads(json.dumps(report(rows), default=lambda v: v.tolist())) == data["groups"][name]
        for k, r in rows.items():
            for t in ("36", "54"):
                if name in original:
                    assert r[t]["initial"] == original[name][k][t]["adaptive"]
                old, first, last = [
                    np.array(r[t][key]["cm"]) for key in ("refined", "initial", "adaptive")
                ]
                np.testing.assert_equal(old[:, [0, 3, 6]], last[:, [0, 3, 6]])
                np.testing.assert_equal(old[:4].sum(1), last[:4].sum(1))
                np.testing.assert_equal(first[:, 2], last[:, 2])
                assert (old[:, 1] <= last[:, 1]).all() and (last[:, 1] <= first[:, 1]).all()
