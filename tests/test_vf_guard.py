import numpy as np
import pytest
from scripts.vf_policy import policies
from scripts.vf_score import evaluate, recognition
from src.vf_guard import accept, design, training_indices


def test_v_f_and_artifact_scores_each_veto_a_proposal():
    p = np.array(
        [
            [0.999, 0, 0.001, 0, 0],
            [0.998, 0, 0.002, 0, 0],
            [0.998, 0, 0, 0.002, 0],
            [0.998, 0, 0, 0, 0.002],
            [0.9985, 0, 0.0005, 0.0005, 0.0005],
            [0.985, 0.015, 0, 0, 0],
            [1.0, 0, 0, 0, 0],
        ]
    )
    proposed = np.ones(len(p), bool)
    proposed[-1] = False
    np.testing.assert_array_equal(accept(proposed, p, 0.99, 0.001), [1, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize("p", [[0] * 5, [1.0, 0, 0, np.nan, 0], [1.0, 0, 0, 0], [1.0, -0.1, 0.1, 0, 0]])
def test_invalid_scores_cannot_authorize_changes(p):
    with pytest.raises(ValueError):
        accept(np.array([True]), np.array([p]), 0.99, 0.001)


def test_quarantine_q_and_sample_training_classes_only():
    y = np.repeat(np.arange(6), 3)
    idx = training_indices(y, np.random.default_rng(42))
    np.testing.assert_array_equal(np.bincount(y[idx]), [50000, 15000, 18000, 7500, 0, 15000])
    with pytest.raises(ValueError):
        training_indices(y[y != 3], np.random.default_rng(42))


def test_feature_order_and_prediction_schema():
    z = np.ones((5, 54))
    z[:, 14:] = np.arange(40)
    x = design(np.ones((5, 66)), z)
    assert x.shape == (5, 176)
    np.testing.assert_array_equal(x[:, 136:], z[:, 14:])
    p = np.eye(5)[[0, 1, 2, 3, 1, 4]]
    np.testing.assert_array_equal(recognition(np.arange(6), p)["cm"], np.eye(5))


def test_primary_is_subset_of_proposed_changes():
    choices = dict(consensus=np.array([True, False, True]), strict=np.zeros(3, bool))
    scored = policies(choices, np.eye(5)[[0, 0, 3]], dict(cautious=["consensus", 0.99, 0.001]))
    np.testing.assert_array_equal(scored["cautious"], [True, False, False])
    np.testing.assert_array_equal(scored["previous"], choices["consensus"])


def test_verified_groups_and_unmatched_counts():
    before = np.array([np.diag([10, 4, 2, 0, 0])])
    before[0, 0, 1] = 1
    before[0, 4, 1] = 1
    args = (
        ["a"],
        before,
        np.array(["a"] * 6),
        np.array([0, 1, 1, 1, 1, 5]),
        np.eye(5)[[0, 1, 1, 1, 1, 4]],
    )
    row = evaluate(*args, dict(clean=np.array([True] + [False] * 5)))["policies"]["clean"]
    assert row["passed"] and row["cm"][4, 1] == 1
    with pytest.raises(AssertionError):
        evaluate(*args[:3], np.ones(6, int), args[4], {})
