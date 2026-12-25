import numpy as np
import pytest
from scripts.ns_evaluate import assess
from scripts.ns_select import choose
from scripts.ns_nested import partition
from scripts.ns_report import audit
from src.ns_decision import revise, combine, regular_score
from src.ns_rhythm import features, weighted_fit


def example(n=10):
    f = np.ones((n, 66))
    z = np.ones((n, 54))
    z[:, :3] = 0.8
    return f, z


def test_feature_shapes_and_no_circular_history():
    f, z = example(1600)
    z[-1, 0] = 0.4
    x = features(f, z)
    assert x.shape == (1600, 133)
    # First 60 and 900 second windows exclude the last interval.
    np.testing.assert_allclose(x[0, [55, 79]], 1, atol=1e-6)
    assert x[-1, 55] < 0.6 and np.isfinite(x).all()
    assert features(*example(1)).shape == (1, 133)


def test_elapsed_window_matches_direct_calculation():
    f, z = example(400)
    z[:, 0] = np.random.default_rng(42).uniform(0.4, 1.1, len(z))
    t = z[:, 0].cumsum()
    x = features(f, z)
    for i in [0, 30, 220, 399]:
        for seconds, col in [(60, 55), (300, 67), (900, 79)]:
            v = z[abs(t - t[i]) <= seconds / 2, 0]
            assert x[i, col] == pytest.approx(z[i, 0] / v.mean())
            assert x[i, col + 3] == pytest.approx(v.std() / v.mean())


def test_individual_morphology_ranks_and_bad_input():
    f, z = example()
    f[:, 42] = np.arange(len(z))
    original = features(f, z)
    f[:, 42] = f[:, 42] * 9 + 5
    np.testing.assert_allclose(features(f, z)[:, 115:], original[:, 115:])
    assert original[0, 115] == pytest.approx(0.1)
    z[1, 2] = 0
    with pytest.raises(ValueError):
        features(f, z)


def test_no_change_to_v_n_or_removed_labels():
    x = features(*example(6))
    p = np.array([0, 2, 1, 1, 1, 1])
    removed = np.array([0, 0, 1, 0, 0, 0], bool)
    x[4, 0] = 0.6
    x[5, 108] = 0.8
    actual = revise(p, removed, np.zeros(6), x, (0.1, 0.9, 0.9))
    np.testing.assert_array_equal(actual, [0, 2, 1, 0, 1, 1])
    np.testing.assert_array_equal(p, [0, 2, 1, 1, 1, 1])
    with pytest.raises(ValueError):
        revise(p, removed, np.full(6, np.nan), x, (0.1, 0.9, 0.9))


def test_agreement_and_stability():
    x = features(*example(4))
    x[2, 70] = 0.3
    x[3, 1] = 0.5
    p = combine(
        dict(short=np.array([0, 0.1, 0, 0]), long=np.array([0.5, 0, 0, 0]), adaptive=np.zeros(4))
    )
    np.testing.assert_allclose(regular_score(p["consensus"], x), [0.5, 0.1, 1, 1])


def test_rule_rejects_non_n_and_uses_both_sources():
    x = features(*example(6))
    p = np.ones(6, int)
    y = np.array([0, 0, 1, 2, 3, 5])
    domain = np.array([0, 1, 1, 0, 0, 0])
    score = np.array([0.01, 0.01, 0.02, 0.03, 0.04, 0.05])
    best = choose(p, p == 0, score, x, y, domain)
    assert best["setting"][0] == 0.01
    assert choose(p, p == 0, score * 0, x, y, domain) is None


def test_nested_patient_leakage_fails_closed():
    d = dict(id=np.array(["A", "A", "B"]), fold=np.array([0, 1, 2]))
    with pytest.raises(ValueError):
        partition(d, [0, 2])


def test_class_metrics_detect_single_lost_s_and_v_changes():
    cm = np.array([np.diag([100, 10, 9, 0, 0])])
    cm[0, 0, 1] = 15
    candidate = cm.copy()
    candidate[0, 0, :2] += [10, -10]
    assert assess(cm, candidate)["failed"] == []
    candidate[0, 1, :2] += [1, -1]
    result = assess(cm, candidate)
    assert "full.S_recall" in result["failed"] and result["lost_s_units"] == 1
    candidate[0, 2, 2] -= 1
    with pytest.raises(AssertionError):
        assess(cm, candidate)


def test_repetition_preserves_training_mass_and_minimum_leaf_size():
    class Recorder:
        min_samples_leaf = 40

        def set_params(self, min_samples_leaf):
            self.min_samples_leaf = min_samples_leaf

        def fit(self, x, y, sample_weight):
            return self.min_samples_leaf, len(x), np.bincount(y, weights=sample_weight)

    n = 100001
    y = np.arange(n) % 2
    leaf, count, mass = weighted_fit(Recorder(), np.ones((n, 1)), y, np.ones(n))
    assert (leaf, count) == (80, n * 2)
    np.testing.assert_allclose(mass, np.bincount(y))


def test_patient_regression_visible_despite_pooled_gain():
    before = np.stack([np.diag([100, 10, 9, 0, 0])] * 2)
    before[:, 0, 1] = 100
    before[0, 0, 0] = 10
    before[0, 1, 0] = 10
    before[1, 3, 1] = 1
    after = before.copy()
    after[0, 0, :2] += [100, -100]
    after[1, 3, :2] += [1, -1]
    result = audit(["A", "B"], before, after)
    assert not result["failed"]
    assert result["losses"]["full.N_precision"] == ["B"]
    assert result["losses"]["matched.N_f1"] == ["B"]
