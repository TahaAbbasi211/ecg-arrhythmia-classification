"""Check patient descriptors, expert disagreement, selection and independent replay."""

import numpy as np
import pytest
from src.domain_review import features, calibrated, estimate, changes, candidates, inference
from scripts.ha_report import DATABASES, audit, frozen, read, report
from scripts.verify_assets import digest
from src.research import REPORT


def test_frozen_experts_can_predict_without_training_dependencies():
    cfg = read("ha-frozen")
    assert cfg["models"] == digest(REPORT / "ha-models.json")
    assert set(cfg["folds"].values()) == set(range(4))
    records = read("cp-mitdb")["groups"]["full"]
    assert len(records) == 21 and "202" not in records
    assert not {f"mitdb-{k}" for k in records}.intersection(cfg["folds"])
    p = np.array([0, 2, 3])
    ids, scores, u = inference(
        np.ones((3, 278)), p, np.ones(3, bool), np.full((3, 2), 0.5), read("ha-models"), cfg
    )
    assert ids.tolist() == [1, 2] and scores.shape == (2, 7)
    assert np.isfinite(scores).all() and (u >= 0).all()


def test_profile_is_unlabeled_and_excludes_own_template():
    p = np.array([0, 1, 2, 3, 3, 6])
    x = np.zeros((len(p), 278), np.float32)
    x[:, 0] = 0.8
    x[:, [150, 214]] = 1
    v = np.ones(len(p), bool)
    v[4] = False
    rank = np.repeat((p == 3)[:, None], 2, axis=1).astype(float)
    ids, a, d = features(x, p, v, rank)
    assert list(ids) == [2, 3, 5]
    assert a.shape == (3, 307) and d.shape == (6,)
    assert a[0, 23] == a[1, 27] == -1
    assert a[1, 23] == a[0, 27] == 1
    with pytest.raises(ValueError):
        features(x, p, v, np.full_like(rank, np.nan))
    ids, s, u = inference(x, p, ~np.ones(len(p), bool), rank, [], {})
    assert not len(ids) and not len(u) and s.shape == (0, 7)


def test_one_profile_broadcast_matches_training_and_changes_calibration():
    cfg = read("ha-frozen")["modes"]["full"]["cal"]
    s = np.array([0.1, 0.5, 0.9])
    d = np.array(cfg["mean"])
    scores = calibrated(s, d, cfg)
    np.testing.assert_allclose(scores, calibrated(s, np.tile(d, (3, 1)), cfg))
    assert not np.allclose(scores, calibrated(s, d + cfg["scale"], cfg))


def test_hierarchy_and_disagreement():
    raw = np.array([[[1, 0.9], [0.5, 0.9], [0.5, 0.9]], [[1, 0.6], [1, 0.6], [1, 0.6]]])
    s, u = estimate(raw, "full")
    assert s[0] < s[1] and u[0] > u[1]
    assert estimate(raw, "no_uncertainty")[0][0] == pytest.approx(0.6)
    assert estimate(raw, "no_hierarchy")[0][0] == pytest.approx(0.9)


def test_guarded_needs_support_margin_and_agreement():
    cfg = read("ha-frozen")
    items = [[i, 3, 3, 0.1, 0.9, 0.4, 0.99, *([0.5] * 4)] for i in range(5)]
    v = [8, 2, 2, 0.08, 0.91, 0.65, 0.99, *([0.5] * 4)]
    assert changes(items + [v], cfg, "guarded") == {8: 3}
    assert changes(items[:-1] + [v], cfg, "guarded") == {}
    assert changes(items + [v], cfg, "locked_v") == {}
    for idx, val in [(3, 0.11), (5, 0.94), (6, 0.95)]:
        other = v.copy()
        other[idx] = val
        assert changes(items + [other], cfg, "guarded") == {}
    with pytest.raises(ValueError):
        changes([[0, 1, 1, *v[3:]]], cfg)


def test_candidates_are_label_free_and_capped_per_route():
    cfg = read("ha-frozen")
    scores = np.tile([0.96, 0.6, 0.999, 0.7, 0.5, 0.4, 0.3], (10, 1))
    items = candidates(
        np.full(10, 3), {i: ("", "REVIEW") for i in range(5)}, np.arange(10), scores, np.zeros(10), cfg
    )
    assert changes(items, cfg, "guarded") == {0: 3, 1: 3, 2: 3}
    assert changes(items[::-1], cfg, "guarded") == {0: 3, 1: 3, 2: 3}


def test_missing_or_changed_parent_decisions_rejected():
    cfg = frozen()["primary"]
    for items in ([], [[1, 3, 6, 3]]):
        with pytest.raises(ValueError):
            audit(dict(n=1, items=items), dict(calls=[[1, 0.99, 3]]), cfg)


@pytest.mark.parametrize("db", (*DATABASES, "ltstdb"))
def test_patient_replay(db):
    result = report(db)
    assert result == read("ha-summary")[db]
    for r in result.values():
        m = r["methods"]["guarded"]
        assert m["protected"] and m["precision"] and not m["correct_V_lost"]
        assert m["recall_gain"] >= 0
        assert r["before"]["F"]["support"] == m["after"]["F"]["support"]
        if db == "svdb":
            assert not r["methods"]["full"]["protected"]
