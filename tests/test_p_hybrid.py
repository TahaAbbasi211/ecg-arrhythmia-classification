import numpy as np
import pytest
from scripts.p_external import patient_map
from scripts.s_data import references
from scripts.s_select import counts
from src.datasets import spec
from src.p_region import P_NAMES, RR_WIDTH, recording, transform
from src.p_decision import changes, decide, protected_score


def example(n=12):
    x = np.ones((n, 84))
    b = np.random.default_rng(42).normal(0, 0.01, (n, 200))
    b[:, 90] = 1
    return x, b


def test_pre_qrs_region_detects_shape_change():
    x, b = example()
    f, wave = recording(x, b)
    b[5, 22:40] += 0.25
    after, signal = recording(x, b)
    assert f.shape == (12, 66) and wave.shape == (12, 4, 64)
    assert after[5, RR_WIDTH + P_NAMES.index("p_error")] > f[5, RR_WIDTH + P_NAMES.index("p_error")]
    np.testing.assert_array_equal(signal[:, 3], wave[:, 3])
    np.testing.assert_array_equal(after[:, :RR_WIDTH], f[:, :RR_WIDTH])


def test_window_scaling_and_polarity():
    x, b = example()
    f, signal = recording(x, b)
    scaled, inverted = recording(x, -100 * b)
    np.testing.assert_allclose(scaled, f, atol=1e-5)
    np.testing.assert_allclose(inverted, -signal, atol=1e-5)


def test_no_context_across_recordings():
    x, b = example()
    g = np.arange(len(x)) % 2
    f, w = transform(x, b, g)
    b[g == 1] = 0
    x[g == 1, 0] = 2.0
    f2, w2 = transform(x, b, g)
    np.testing.assert_array_equal(f[g == 0], f2[g == 0])
    np.testing.assert_array_equal(w[g == 0], w2[g == 0])
    assert np.isfinite(f2).all() and np.isfinite(w2).all()


def test_single_beat_and_bad_wave():
    x, b = example(1)
    f, w = recording(x, b)
    assert np.isfinite(f).all() and np.isfinite(w).all()
    b[0, 10] = np.nan
    with pytest.raises(ValueError):
        recording(x, b)


def test_conditional_switch_and_v_lock():
    scores = np.array([[0.9, 0.1, 0], [0.1, 0.9, 0], [0.2, 0.1, 0.7], [0.1, 0.9, 0]])
    prob = np.array([0.99, 0.1, 1.0, 0.1])
    f = np.ones((4, 66))
    f[-1, RR_WIDTH + P_NAMES.index("qrs_corr")] = 0.2
    p = protected_score(scores, prob, f, 0.9)
    np.testing.assert_array_equal(decide(scores, p, [0.05, 0.95, 0.9, 0.2]), [1, 0, 2, 1])
    with pytest.raises(ValueError):
        decide(scores, p, [0.05, 0.95, 0.2, 0.9])


def test_grid_counts_equal_direct_scoring():
    rng = np.random.default_rng(7)
    scores = rng.random((500, 3))
    y = np.arange(500) % 6
    prob = rng.random(500)
    missed = np.array([3, 5, 7, 9])
    ref, up, down = changes(scores, prob, y, missed)
    direct = counts(y, decide(scores, prob, (0.15, 0.9, 0.7, 0.1)), missed)
    delta = up[0.15, 0.7] + down[0.9, 0.1]
    np.testing.assert_array_equal(ref["full"] + delta, direct["full"])
    np.testing.assert_array_equal(ref["matched"] + delta[:4, :4], direct["matched"])


def test_holdout_subject_linkage_and_reference_accounting():
    mapping = patient_map(spec("edb")["records"])
    assert len(set(mapping.values())) == 79 and mapping["e0118"] == mapping["e0122"]
    assert mapping["e0129"] == mapping["e0133"]
    y, missed = references(np.array([100, 300, 450]), np.array([100, 200, 300]), np.array([0, 1, 4]))
    np.testing.assert_array_equal(y, [0, 4, 5])
    np.testing.assert_array_equal(missed, [0, 1, 0, 0])


def test_neural_scores_and_class_mass():
    torch = pytest.importorskip("torch")
    from src.p_hybrid import Hybrid, predict, sample_weights

    y = np.array([0, 0, 0, 1, 1, 1, 2])
    weights = sample_weights(y, np.array([1, 1, 2, 1, 2, 2, 2]))
    np.testing.assert_allclose([weights[y == i].sum() for i in range(3)], [0.75, 0.25, 0])
    f, w = recording(*example())
    for width in (0, 42, 66):
        model = Hybrid(width)
        state = dict(
            width=width, model=model.state_dict(), mean=torch.zeros(width), std=torch.ones(width)
        )
        p = predict(state, w, f[:, :width])
        assert p.shape == (12,) and np.all((0 <= p) & (p <= 1))


def test_archived_patient_splits():
    from scripts.p_report import read

    patients = set(read("oof")["by_patient"])
    assert len(patients) == 54
    folds = {}
    for family in ("cnn_rr", "qrs_rr", "cnn", "hybrid", "ds1_only"):
        history = read(family)["history"]
        for seed in [42, 73] if family == "hybrid" else [42]:
            held = []
            for run in history:
                if run["seed"] != seed:
                    continue
                valid = set(run["validation"])
                held.extend(run["validation"])
                assert folds.setdefault(run["fold"], valid) == valid
                expected = patients - valid
                if family == "ds1_only":
                    expected = {p for p in expected if p.startswith("mitdb-")}
                assert expected == set(run["train"])
            assert sorted(held) == sorted(patients)
    assert set(folds) == set(range(4))


def test_audit_catches_extra_detections_reassigned_to_n():
    from scripts.p_report import assess
    from scripts.s_guard import aggregate

    # Correct an N->S error but reassign an extra S detection to N.
    y = np.array([0, 0, 1, 2, 5])
    row = {
        kind: counts(y, np.asarray(pred), np.zeros(4, dtype=int))
        for kind, pred in (("reference", [0, 1, 1, 2, 1]), ("candidate", [0, 0, 1, 2, 0]))
    }
    result = assess(aggregate({"only": row}))
    assert result["failed"] == ["full.N_precision"]
    assert result["unmatched_n_change"] == {"only": 1}
    np.testing.assert_allclose(result["full"]["N"]["intervals_95"]["precision"], [-1 / 3, -1 / 3])
    np.testing.assert_array_equal(result["full"]["V"]["intervals_95"]["recall"], [0, 0])


def test_binary_control_export():
    import json
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    from scripts.p_export_controls import binary_model
    from src.batch import predict
    from src.portable import hgb_predict_proba

    x = np.random.default_rng(42).normal(size=(111, 42))
    y = (x[:, 4] > 0.3).astype(int)
    with threadpool_limits(1):
        tree = HistGradientBoostingClassifier(max_iter=3, random_state=42).fit(x, y)
        model = json.loads(json.dumps(binary_model(tree)))
        expected = tree.predict_proba(x)
    np.testing.assert_allclose(predict(model, x)[:, :2], expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(hgb_predict_proba(model, x[0]), expected[0], atol=1e-12, rtol=0)
