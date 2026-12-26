import numpy as np
import pytest
from scripts.fusion_train import partition
from scripts.fusion_freeze import select
from scripts.fusion_score import flag_metrics, changes, combine
from src.fusion import sample, qrs_features


def test_gain_offset_and_polarity():
    b = np.random.default_rng(42).standard_normal((30, 200))
    z = np.ones((len(b), 54))
    z[:8, 3] = 0.8
    x = qrs_features(b, z)
    assert x.shape == (30, 114)
    assert x.dtype == np.float32
    np.testing.assert_array_equal(x[:, :54], z.astype(np.float32))
    np.testing.assert_allclose(qrs_features(-2 * b + 7, z), x, atol=1e-6)


def test_single_flat_beat_and_rejected_nan():
    b = np.zeros((1, 200))
    z = np.ones((1, 54))
    assert np.isfinite(qrs_features(b, z)).all()
    b[0, 90] = np.nan
    with pytest.raises(ValueError):
        qrs_features(b, z)


def test_neighbor_features_do_not_wrap():
    b = np.random.default_rng(1).normal(size=(20, 200))
    z = np.ones((20, 54))
    z[-1, 3] = 0.65
    x = qrs_features(b, z)
    # First two preceding neighbor intervals must equal the first value.
    np.testing.assert_array_equal(x[0, [89, 93]], [1, 1])
    np.testing.assert_array_equal(x[-1, [97, 101]], np.float32([0.65, 0.65]))


def test_no_subject_across_mining_boundaries():
    d = dict(id=np.array(["A", "B", "A"]), fold=np.arange(3))
    with pytest.raises(ValueError):
        partition(d, [0, 1])


def test_hard_negative_sampling_preserves_positives_and_excludes_q():
    y = np.r_[np.zeros(16000, int), [3, 3, 4, 5]]
    ids = sample(y, np.arange(len(y)), np.random.default_rng(1), np.arange(len(y), dtype=float))
    assert set(range(8500, 16002)) <= set(ids)
    assert (y[ids] == 0).sum() == 15000 and (y[ids] == 3).sum() == 3002
    assert 16002 not in ids
    with pytest.raises(ValueError):
        sample(y, ids[: len(y)], np.random.default_rng(1), np.full(len(y), np.nan))


def test_review_counts_misses_extras_and_ignores_q():
    y = np.array([0, 1, 2, 3, 3, 4, 5])
    m = flag_metrics(y, np.array([0, 0, 0, 1, 0, 1, 1], bool), 1)
    assert m["support"] == 3 and m["flagged"] == 2
    assert m["f1"] == pytest.approx(0.4)
    assert flag_metrics(np.array([0]), np.array([False]))["recall"] is None


def test_robust_selection_respects_ties():
    y = np.array([3, 3, 3, 0, 2, 0, 4])
    p = np.array([0.9, 0.8, 0.6, 0.6, 0.5, 0.2, 1.0])
    dominant = np.array([1, 1, 0, 0, 0, 0, 0], bool)
    threshold, value = select(y, p, dominant, 0, 0)
    assert threshold == 0.6 and value == pytest.approx(2 / 3)


def test_low_f_required_only_for_additions():
    p = np.tile([0.995, 0.002, 0.001, 0.001, 0.001], (4, 1))
    p[0] = [1, 0, 0, 0, 0]
    trial = changes(np.array([1, 1, 1, 0], bool), p, np.array([0.8, 0.002, 0.0001, 0]), 0.001)
    np.testing.assert_array_equal(trial["previous"], [1, 0, 0, 0])
    np.testing.assert_array_equal(trial["screened"], [1, 0, 1, 0])
    np.testing.assert_array_equal(trial["unscreened"], [1, 1, 1, 0])
    with pytest.raises(ValueError):
        changes(np.ones(4, bool), p, np.full(4, np.nan), 0.001)


def test_geometric_mean_uses_both_specialists():
    out = combine(np.eye(5), dict(qrs=np.ones(5), mined=np.full(5, 0.25)))
    np.testing.assert_allclose(out["combined"], 0.5)


def test_paired_fusion_comparison_excludes_resamples_without_f():
    from scripts.fusion_report import paired

    empty = dict(support=0, flagged=3, true=0)
    assert paired([dict(previous=empty, primary=empty)])["valid"] == 0
    result = paired(
        [dict(previous=dict(support=1, flagged=0, true=0), primary=dict(support=1, flagged=1, true=1))]
    )
    np.testing.assert_allclose(result["interval"], [1, 1])
