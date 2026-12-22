import numpy as np
import pytest

from scripts.s_select import counts, qualifies, summary
from scripts.s_validate import paired
from src.s_specialist import context, design, forest_score, grouped_features, revise, stability


def features(intervals):
    x = np.ones((len(intervals), 84))
    x[:, 0] = intervals
    x[:-1, 1] = x[1:, 0]
    return x


def test_context_uses_only_own_recording():
    x = features([0.8, 0.4, 0.6, 0.7, 0.5, 0.5, 0.4, 0.7])
    groups = np.arange(len(x)) % 2
    for extractor in (context, stability):
        left = grouped_features(x, groups, extractor)
        changed = x.copy()
        changed[groups == 1, :3] *= 3
        right = grouped_features(changed, groups, extractor)
        np.testing.assert_array_equal(left[groups == 0], right[groups == 0])
        np.testing.assert_array_equal(left[groups == 0], extractor(x[groups == 0]))


def test_context_short_and_invalid():
    x = features([1.0])
    z = context(x)
    assert np.isfinite(z).all()
    assert design("rr_extra", x, z).shape == (1, 42)
    assert design("rr_wide", x, z).shape == (1, 54)
    with pytest.raises(ValueError):
        context(features([0, 1]))
    with pytest.raises(ValueError):
        context(np.zeros((0, 84)))


def test_decision_lock_and_boundary():
    pred = revise([2, 0, 1, 1, 2], [0.0, 0.54, 0.539, 1.0, 1.0], 0.54)
    np.testing.assert_array_equal(pred, [2, 1, 0, 1, 2])
    with pytest.raises(ValueError):
        revise([0], [np.nan], 0.5)
    with pytest.raises(ValueError):
        revise([0, 1], [0.3], 0.5)


def test_stability_attenuates_repeated_large_changes():
    assert np.all(stability(features([1.0] * 40)) == 1)
    assert np.all(stability(features([0.4, 1.0] * 20)) < 0.5)


def test_binary_tree_array_traversal():
    payload = {
        "tiny": np.array(
            [[0, 0.5, 1, 2, 0], [-2, -2, -1, -1, 0.1], [-2, -2, -1, -1, 0.9], [-2, -2, -1, -1, 0.5]]
        ),
        "tiny_roots": np.array([0, 3]),
    }
    np.testing.assert_allclose(forest_score(payload, "tiny", [[0.5, 0.0], [1.0, 0.0]]), [0.3, 0.7])


def test_exclude_q_include_f_misses_and_unpaired_predictions():
    m = counts(np.array([0, 1, 2, 3, 4, 5]), np.array([0, 1, 2, 0, 1, 1]), [1, 2, 3, 4])
    assert m["matched"].sum() == 4
    assert m["full"].sum() == 15
    assert m["full"][4, 1] == 1 and m["full"][3, 0] == 1
    assert m["full"][1, 4] == 2


def test_no_tradeoff_gate():
    y = np.array([0, 0, 0, 1, 1, 1, 2])

    def result(p):
        return summary(counts(y, np.array(p), np.zeros(4, dtype=int)))

    before = result([0, 0, 0, 0, 0, 1, 2])
    assert qualifies(before, result(y))
    assert not qualifies(before, result([1, 0, 0, 1, 1, 1, 2]))
    assert not qualifies(before, result([0, 0, 0, 1, 1, 1, 1]))
    assert not qualifies(before, before)


def test_paired_resampling_cancels_identical_records():
    cm = np.stack([np.eye(4, dtype=int), np.ones((4, 4), int)])
    for item in paired(cm, cm, draws=100).values():
        np.testing.assert_array_equal(item["interval"], [0.0, 0.0])
        assert item["valid"] == 100
