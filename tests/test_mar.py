"""Morphology refinement, patient risk control and paired ECG evaluation."""

import json
from pathlib import Path
import numpy as np
import pytest
from scipy.special import expit
from scripts.dro_report import read
from scripts.mar_freeze import protocol
from scripts.mar_more import FILE, PRIOR, records
from scripts.mar_report import report
from scripts.mar_review import audit
from scripts.verify_assets import digest
from src.mar import conformal, decide, design, fit, refine, retrieve
from src.mar_guard import guarded
from src.encoder_features import COLUMNS, DIM


def test_query_refinement_matches_explicit_donor_interpolation():
    rng = np.random.default_rng(42)
    z, keys, means = [rng.normal(size=(n, 4)) for n in (5, 6, 3)]
    result = refine(z, keys, means, np.array([0, 2, 5]))
    for i, query in enumerate(z):
        for j, donor in enumerate((keys[:2], keys[2:5], keys[5:])):
            dist = np.linalg.norm(donor - query, axis=1)
            key = donor[dist.argmin()]
            base = np.linalg.norm(means[j] - query)
            w = 0.25 + 0.5 * expit(3 * (base - dist.min()))
            blended = means[j] * (1 - w) + key * w
            np.testing.assert_allclose(result[i, j], [dist.min(), base, np.linalg.norm(blended - query)])


def test_donor_exclusion_and_empty_rows():
    bank = read("cpr-frozen")["bank"]
    x = np.zeros((1, len(COLUMNS) + DIM))
    person = bank["classes"][0]["people"][0]
    before = retrieve(x, person, bank)
    for group in bank["classes"]:
        if person in group["people"]:
            i = group["people"].index(person)
            idx = [*group["starts"], len(group["keys"])]
            for j in range(idx[i], idx[i + 1]):
                group["keys"][j] = [333.0] * len(group["keys"][j])
            group["means"][i] = [333.0] * len(group["means"][i])
    np.testing.assert_allclose(before, retrieve(x, person, bank))
    assert retrieve(x[:0], person, bank).shape == (0, 3, 2)


def test_patient_order_statistic_and_finite_sample_abstention():
    assert conformal([]) == 1 and conformal([0.2] * 18) == 1
    assert conformal([0.2] * 18 + [0.65]) == 0.65
    assert conformal([0.2] * 38 + [0.9]) == 0.2
    for invalid in ([np.nan], [-0.1], [1.01]):
        with pytest.raises(ValueError):
            conformal(invalid)
    with pytest.raises(ValueError):
        conformal([0.5], 0)


def test_threshold_ties_and_restricted_grid():
    x = np.zeros((2, len(COLUMNS) + DIM))
    for k, value in dict(
        s_ssl_nearest=0.1, v_ssl_nearest=0.5, n_ssl_nearest=0.7, s_local=0.1, width=1.0
    ).items():
        x[:, COLUMNS.index(k)] = value
    prior = np.array([0, 2, 3, 2, 1])
    keep = np.ones(5, bool)
    args = prior, keep, np.array([1, 3]), x, np.ones((2, 5)), np.ones((2, 3, 2))
    q = np.array([0.65, 0.66])
    result, r = decide(*args, q, 0.65)
    assert r.tolist() == [0, 2] and result.tolist() == [0, 2, 3, 1, 1]
    assert guarded(*args, x[:, 0], q, 0.65)[1].tolist() == [0, 2]
    with pytest.raises(ValueError):
        decide(*args, np.array([np.nan, 0.5]), 0.6)
    keep[3] = False
    with pytest.raises(ValueError):
        decide(*args, q, 0.65)


def test_recalibration_and_independent_patients():
    p = np.array([0.25, 0.4, 0.6, 0.7])
    m = np.ones((4, 3, 2))
    a = design(p, p, m, "full")
    y = np.array([1, 0, 1, 2])
    with pytest.raises(ValueError):
        fit(a, y, np.zeros(4))
    with pytest.raises(ValueError):
        design(p, p, m, "unknown")
    cfg = read("mar-frozen")
    split = cfg["protocol"]
    assert split == protocol()
    assert len(split["risk"]) == 20 and len(split["score"]) == 43
    exclude = set(split["bank"] + split["score"] + split["risk"])
    assert len(exclude) == 158 and "svdb-852" not in exclude
    for k in ("risk", "bank", "score"):
        with pytest.raises(ValueError):
            list(audit({}, split[k][0]))
    for model in cfg["models"].values():
        assert sorted(model["maxima"]) == split["risk"]
        assert model["limit"] == conformal(list(model["maxima"].values()))


def test_later_sample_never_reuses_previous_intervals():
    source = json.loads(PRIOR.read_text())
    later = json.loads(FILE.read_text())
    assert set(later) == {d + "-" + k for d, k in records()} and len(later) == 104
    for key, prev in source.items():
        r = later[key]
        assert prev["size"] == r["size"]
        assert abs(r["start"] - prev["start"]) >= r["size"]
        assert r["start"] >= r["size"] * (1 if key.startswith("edb-") else 6)


def test_window_counts_and_safety_at_both_tolerances():
    saved = read("mar-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = report(read("mar-records"))
    assert json.loads(json.dumps(groups, default=lambda v: v.tolist())) == saved["groups"]
    for cohort in groups.values():
        for r in cohort.values():
            new = r["full"]
            assert new["wrong"] == new["lost_v"] == new["outside"] == 0
            assert new["regressions"] == new["window_regressions"] == 0
            for k in ("N", "F"):
                assert new[k] == r["before"][k]
            assert new["V"]["recall"] == r["before"]["V"]["recall"]
    for t in ("36", "54"):
        a = groups["target"][t]
        assert a["before"]["s_as_v"] == 56 and a["full"]["s_as_v"] == 53
        assert a["locked"]["wrong"] == 3 and a["restricted"]["correct"] == 3
        held = groups["independent"][t]
        assert held["subjects"] == 238 and held["locked"]["correct"] == 0
        assert held["local"]["correct"] == held["full"]["correct"] == 2
        assert groups["all_windows"][t]["windows"] == 1348
        assert groups["later"][t]["full"]["correct"] == groups["paced"][t]["full"]["correct"] == 0


def test_reliability_counts_patient_mass_and_reproduces_scores():
    saved = read("mar-calibration")
    archive = read("mar-summary")["groups"]
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    for group, r in saved["groups"].items():
        source = archive[group]["36"]
        assert len(r["patients"]) == source["with_candidates"]
        for name, stats in r["scores"].items():
            mass, pred, target = np.asarray(stats["bins"])
            assert mass.sum() == pytest.approx(1)
            assert np.abs(pred - target).sum() == pytest.approx(stats["ece"])
            for loss in ("nll", "brier"):
                assert stats[loss] == pytest.approx(source["patient_mean"][name][loss])
        a = r["scores"]
        assert a["full"]["nll"] < a["previous"]["nll"]
        assert (a["full"]["ece"] < a["previous"]["ece"]) == (group == "svdb_test")
