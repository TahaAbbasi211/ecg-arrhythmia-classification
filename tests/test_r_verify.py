import numpy as np
import pytest

from scripts.r_evaluate import failures, score_block
from scripts.r_signals import blocks
from scripts.s_data import references
from scripts.s_select import counts
from src.r_verify import evidence, confirm, reject


RULES = {"S": dict(shape=0.50, slope=0.2, timing=0), "all": dict(shape=0.95, slope=0.5, timing=0.95)}


def test_evidence_local_slope_and_singleton():
    x = np.ones((9, 84))
    b = np.zeros((9, 200))
    b[:, 90] = 1
    b[4, 90] = 0.1
    z = evidence(x, b)
    assert z.shape == (9, 54) and np.isfinite(z).all()
    assert z[4, 27] == pytest.approx(0.1)
    np.testing.assert_allclose(z, evidence(x, 3 * b))
    assert np.isfinite(evidence(x[:1], b[:1])).all()
    b[0, 0] = np.inf
    with pytest.raises(ValueError):
        evidence(x, b)


def test_confirm_preserves_non_s_and_requires_both_scores_for_broad():
    pred = np.array([0, 1, 1, 2, 2, 1])
    z = np.zeros((6, 54))
    z[:, 27] = [0.1, 0.2, 0.3, 0.2, 0.1, 0.7]
    shape = np.array([1, 0.5, 0.5, 0.99, 0.99, 1])
    timing = np.array([1, 0, 1, 0.94, 0.96, 1])
    np.testing.assert_array_equal(confirm(pred, shape, timing, z, RULES, "S"), [0, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(confirm(pred, shape, timing, z, RULES, "all"), [1, 1, 0, 0, 1, 0])
    with pytest.raises(ValueError):
        reject(pred, shape * 2, 0.5, "S")
    with pytest.raises(ValueError):
        reject(pred, shape, 0.5, "bad")


def test_matched_suppression_is_a_miss_and_q_is_excluded():
    p = np.array([20, 120, 240, 360, 480, 600])
    idx = np.arange(1, 5)
    y = np.array([0, 1, 4, 0, 2])
    a = np.array([20, 120, 240, 480, 600])
    paths = {"base": (np.array([1, 1, 1, 0]), np.array([True, False, True, False]))}
    row = score_block(a, y, p, idx, paths)["base"]
    np.testing.assert_array_equal(row["detector"], [4, 0, 1])
    np.testing.assert_array_equal(row["removed"], [0, 1, 0, 0, 0, 1])
    assert row["full"][1, 4] == 1 and row["full"][4, 1] == 0
    assert row["full"].sum() == 4 and row["matched"].sum() == 1


def test_reassign_tied_peak_when_first_is_removed():
    p = np.array([50, 150, 222, 350])
    a = np.array([50, 186, 350])
    y = np.array([0, 1, 0])
    paths = {"first": (np.array([1, 0]), np.array([True, False]))}
    row = score_block(a, y, p, np.array([1, 2]), paths)["first"]
    np.testing.assert_array_equal(row["detector"], [3, 0, 0])
    assert row["full"][1, 0] == 1 and row["full"][1, 4] == 0


def test_fast_matching_equals_complete_rematch():
    rng = np.random.default_rng(42)
    for _ in range(10):
        peaks = np.cumsum(rng.integers(72, 200, 120))
        idx = np.arange(1, len(peaks) - 1)
        a = peaks[::2] + rng.integers(-36, 37, len(peaks[::2]))
        labels = rng.integers(0, 5, len(a))
        pred = rng.integers(0, 3, len(idx))
        remove = rng.random(len(idx)) < 0.2
        row = score_block(a, labels, peaks, idx, {"test": (pred, remove)})["test"]
        y, missed = references(peaks[idx[~remove]], a, labels)
        direct = counts(y, pred[~remove], missed)
        for mode, cm in direct.items():
            np.testing.assert_array_equal(row[mode], cm)


def test_gates_keep_detector_and_class_recall():
    stats = {f"{k}_{metric}": 0.7 for k in "NSV" for metric in ("precision", "recall", "f1")}
    old = dict(matched=stats, full=stats, detector=dict(fp=10, fn=1))
    new = dict(matched=stats, full=dict(stats, S_precision=0.75), detector=dict(fp=9, fn=1))
    assert failures(old, new) == []
    for k in ("V_recall", "N_precision", "S_recall", "S_f1"):
        assert failures(old, dict(new, full=dict(new["full"], **{k: 0.6}))) == ["full." + k]
    assert failures(old, dict(new, detector=dict(fp=9, fn=2))) == ["detector.fn"]


def test_signal_blocks_cover_every_sample_once():
    for length in (128 * 3600, 128 * 3600 + 1, 10828800):
        parts = blocks(length, 128)
        assert parts[0][0] == 0 and parts[-1][-1] == length
        assert all(0 < b - a <= 128 * 3600 for a, b in parts)
        assert all(b == c for (_, b), (c, _) in zip(parts, parts[1:]))


def test_s_error_attribution_counts_false_detections_separately():
    from scripts.r_report import attribution

    cm = np.zeros((5, 5), dtype=int)
    cm[:, 1] = [3, 7, 2, 2, 6]
    result = attribution({"case": {"base-S": {"full": cm}}})
    assert result["precision_if_remaining_extras_removed"] == 0.5
    assert result["predicted_s_by_reference"]["extra"] == 6
    assert result["false_s_by_unit"]["case"] == 13
