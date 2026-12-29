"""Patient isolation, temporal voting and exact paired audit checks."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.piv_cache import cache, fresh
from scripts.piv_extra import FILE, FIRST, SECOND, cache as raw
from scripts.piv_report import report
from scripts.piv_review import audit
from scripts.piv_train import protocol, domain
from scripts.verify_assets import digest
from src.mar import conformal
from src.piv import apply, cutoff, learn, project, votes
from src.piv_guard import protected
from src.encoder_features import COLUMNS


def test_metric_is_invariant_to_patient_names_and_uniform_replication():
    rng = np.random.default_rng(413)
    x = rng.normal(size=(48, 7))
    y = np.tile(np.arange(3), 16)
    u = np.repeat(np.arange(8), 6)
    a = learn(x, y, u)
    ids = np.r_[np.arange(len(u)), np.flatnonzero(u == 2)]
    b = learn(x[ids], y[ids], 100 - u[ids])
    np.testing.assert_allclose(project(x, a), project(x, b), atol=1e-8)
    assert not np.allclose(project(x, a), project(x, learn(x, y, u, 0)))
    with pytest.raises(ValueError):
        learn(x, y, np.zeros_like(u))


def test_votes_exclude_self_removed_and_distant_beats():
    t = np.arange(1001) * 360
    b = np.full(len(t), 2)
    keep = np.ones(len(t), bool)
    idx = np.array([500])
    assert not votes(t, b, keep, idx).any()
    b[100] = 1
    assert not votes(t, b, keep, idx).any()
    b[496] = 1
    v = votes(t, b, keep, idx)[0]
    assert v[0] > 0 and v[1] == 0 and v[2] > 0 and v[3] == 1
    keep[496] = False
    assert not votes(t, b, keep, idx).any()
    assert votes(t, b, keep, idx[:0]).shape == (0, 4)
    with pytest.raises(ValueError):
        votes(t[::-1], b, keep, idx)


def test_one_risk_maximum_per_patient_and_no_extrapolation():
    names = [f"d-{i}" for i in range(19)]
    u = np.array([names[0], names[0], names[1], names[2]])
    y = np.array([0, 2, 1, 2])
    q = np.array([0.5, 0.75, 0.9, 0.95])
    r = np.array([1, 1, 1, 0])
    result = cutoff(names, u, y, q, r)
    assert result["limit"] == 0.75 and len(result["maxima"]) == 19
    assert cutoff(names[:-1], u, y, q, r)["limit"] == 1
    with pytest.raises(ValueError):
        cutoff(names[1:], u, y, q, r)
    keep = np.ones(4, bool)
    prior = np.full(4, 2)
    assert apply(prior, keep, np.arange(4), q, r, 0.75)[0].tolist() == [2, 2, 1, 2]
    assert (prior == 2).all()
    keep[0] = False
    with pytest.raises(ValueError):
        apply(prior, keep, np.arange(4), q, r, 0)


def test_near_v_veto_is_applied_before_overriding_the_label():
    x = np.zeros((3, len(COLUMNS)))
    x[:, COLUMNS.index("v_ssl_nearest")] = [0.03, 0.7, 0.03]
    a = dict(prior=np.array([0, 2, 2, 2, 3]), keep=np.ones(5, bool), idx=np.array([1, 2, 3]), x=x)
    final, r = protected(a, np.array([0.5, 0.5, 0.9]), np.array([2, 2, 2]), 0.6)
    assert final.tolist() == [0, 2, 1, 1, 3] and r.tolist() == [0, 2, 2]


def test_nested_domain_partitions_and_artifacts():
    cfg = read("piv-frozen")
    split = cfg["protocol"]
    assert split == protocol()
    seen = set()
    for key, plan in split["plans"].items():
        members = split["fit"] + split["score"] + plan["score"] + plan["risk"] + plan.get("test", [])
        assert len(set(members)) == len(members) and "svdb-852" not in members
        if key.startswith("fold"):
            assert (len(plan["test"]), len(plan["score"]), len(plan["risk"])) == (20, 40, 20)
            for name in plan["test"]:
                assert domain(name, cfg) == key and name not in seen
                seen.add(name)
        for risk in [head["domains"][key] for head in cfg["heads"].values()] + [read("piv-guard")[key]]:
            assert set(risk["maxima"]) == set(plan["risk"])
            assert conformal(list(risk["maxima"].values())) == risk["limit"]
    assert len(seen) == 80
    assert domain("ltstdb-new", cfg) is None
    for name in (split["fit"][0], split["score"][0], split["plans"]["svdb"]["risk"][0]):
        with pytest.raises(ValueError):
            list(audit({}, name))


def test_fresh_inputs_do_not_overlap_archived_grids_or_prior_windows():
    previous = [json.loads(path.read_text()) for path in (FIRST, SECOND)]
    sample = json.loads(FILE.read_text())
    assert len(sample) == len(fresh()) == 100
    for d, k in fresh():
        db = d.removeprefix("fresh-")
        key = db + "-" + k
        assert raw(db, k) != cache("extra-" + db, k)
        r = sample[key]
        for old in previous:
            assert r["size"] == old[key]["size"] and abs(r["start"] - old[key]["start"]) >= r["size"]
        assert r["start"] >= r["size"] * (1 if db == "edb" else 6)


def test_both_tolerances_reproduce_archive_without_class_regressions():
    saved = read("piv-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = report(read("piv-records"))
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
        assert a["before"]["s_as_v"] == 53 and a["full"]["s_as_v"] == 50
        assert a["locked"]["wrong"] == 3
        assert groups["fit"][t]["before_veto"]["lost_v"] == 1
        lt = groups["ltstdb_all"][t]
        assert lt["locked"]["correct"] == lt["full"]["correct"] == 31
        assert lt["full"]["helped"] == 2
        assert groups["ltstdb_without_largest"][t]["full"]["correct"] == 1
        assert groups["all_windows"][t]["windows"] == 1448
        assert groups["fresh"][t]["full"]["correct"] == 0


def test_pooled_calibration_matches_grouped_losses():
    archive = read("piv-summary")["groups"]
    saved = read("piv-calibration")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    for group, data in saved["groups"].items():
        reference = archive[group]["36"]
        assert len(data["patients"]) == reference["with_candidates"]
        for mode, loss in reference["patient_mean"].items():
            stats = data["scores"][mode]
            mass, pred, target = np.asarray(stats["bins"])
            assert mass.sum() == pytest.approx(1)
            assert np.abs(pred - target).sum() == pytest.approx(stats["ece"])
            for name in ("nll", "brier"):
                assert loss[name] == pytest.approx(stats[name])
        scores = data["scores"]
        assert scores["full"]["ece"] < scores["previous"]["ece"]


def test_sensitivity_removes_dominant_patient_from_every_role():
    data = read("piv-sensitivity")
    for path, sha in data["sources"].items():
        assert digest(Path(path)) == sha
    for fold in data["folds"].values():
        plan = fold["plan"]
        names = sum(plan.values(), [])
        assert len(names) == len(set(names)) == 79
        assert data["excluded"] not in names
        assert set(fold["revised"]["maxima"]) == set(plan["risk"])
    assert data["locked"] == data["revised"] == [0, 1, 0, 0, 0, 0]
    assert data["helped"] == ["ltstdb-s2050"]
    scores = data["calibration"]["scores"]
    assert scores["refit"]["ece"] < scores["previous"]["ece"]
    assert scores["original"]["nll"] == pytest.approx(
        read("piv-calibration")["groups"]["ltstdb_without_largest"]["scores"]["full"]["nll"]
    )
