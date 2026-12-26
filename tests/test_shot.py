import numpy as np
import pytest
from src.shot_policy import annotations, review_ids, active_ids, evidence, select, support, NAMES
from scripts.shot_report import verify, folds, SOURCES


def test_disjoint_episode_with_short_pools():
    pytest.importorskip("torch")
    from src.shot_encoder import episode, pools

    rng = np.random.default_rng(42)
    y = np.repeat([0, 2, 3], 3)
    p = np.repeat([0, 1, 2], 3)
    with pytest.raises(ValueError):
        pools(y, p)
    groups = pools(y, p * 0)[0]
    for k in (1, 3, 5):
        seq = episode(groups, rng, k)
        assert not set(seq[: 3 * k]) & set(seq[3 * k :])
        np.testing.assert_array_equal(y[seq[3 * k :]], np.repeat([0, 2, 3], 4))


def test_review_does_not_accept_query_labels_or_duplicate_peaks():
    peaks = np.array([90, 210, 310, 500])
    valid = np.array([True, True, True, False])
    labels = annotations(peaks, [(210, "F"), (310, "V")], valid)
    assert labels.tolist() == [-1, 3, 2, -1]
    for bad in [[(501, "F")], [(90, "N"), (90, "F")], [(500, "V")], [(210, "bad")]]:
        with pytest.raises(ValueError):
            annotations(peaks, bad, valid)
    with pytest.raises(ValueError):
        annotations(np.arange(16), [(i, "N") for i in range(16)], np.ones(16, bool))


def test_sparse_selection_is_bounded_and_label_free():
    rng = np.random.default_rng(73)
    y = np.repeat([0, 2, 3], 30)
    valid = np.arange(len(y)) % 3 != 1
    z = {k: rng.normal(size=(len(y), 32)) for k in NAMES}
    for ids in (review_ids(y, valid), active_ids(y, valid, z)):
        assert len(set(ids)) == len(ids) == 15 and valid[ids].all()
    assert [len(g) for g in support(y, valid, 5)] == [5, 5, 5]


def test_fallback_query_guard_and_cap():
    prior = np.array([0, 2, 3, 0, 0, 0, 1, 2, 3, 4, 6, 0, 0, 0, 0, 0])
    x = np.zeros((len(prior), 278), np.float32)
    a = np.zeros((len(prior), 32), np.float32)
    a[:, 2] = 1
    a[:3] = np.eye(3, 32)
    x[:, 150:182] = a
    x[:, 214:246] = a
    z = {k: a for k in NAMES}
    valid = np.ones(len(prior), bool)
    rule = (0.6, 0.3, 0.95, 0.05)

    def score(y):
        return evidence(x, z, prior, valid, np.asarray(y), 6)

    assert select(score([0, 2, 3]), rule).tolist() == [11, 12, 13]
    assert not len(select(score([0, 2, 0]), rule))
    with pytest.raises(ValueError):
        score([0, 2, 3, 3])
    valid[2] = False
    assert not len(select(score([0, 2, 3]), rule))


def test_meta_training_groups():
    assert folds()["primary"] == "shot_5"


@pytest.mark.parametrize("db", SOURCES)
def test_disjoint_suffix_and_full_comparator(db):
    for arm, result in verify(db).items():
        primary = result["primary"]
        assert primary["lost_N"] == 0 and primary["other"] <= primary["gain"]
        expected = {("development", "full"): 6, ("ltdb", "full"): 6, ("ltstdb", "remaining"): 5}
        assert primary["gain"] == expected.get((db, arm), 0)
        if primary["gain"]:
            assert primary["benefit"] >= 2 and primary["other"] > 0
        assert result["budget"]["lost_N"] == result["active"]["lost_N"] == 0


def test_ablations_cannot_rank_by_omitted_signal():
    v = dict(
        index=np.arange(4),
        all=np.array([0.95, 0.89, 0.88, 0.87]),
        all_margin=np.full(4, 0.4),
        shape=np.array([0.81, 0.82, 0.83, 0.99]),
        contrast=np.full(4, 0.1),
    )
    rule = (0.8, 0.3, 0.8, 0.05)
    assert select(v, rule, mode="shape_only", cap=1).tolist() == [3]
    assert select(v, rule, mode="no_shape", cap=1).tolist() == [0]
    v["all_margin"][:] = -1.5
    assert len(select(v, rule, mode="ranking")) == 3
