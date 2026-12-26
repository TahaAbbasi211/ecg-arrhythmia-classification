"""Sequential support, spending limits and the locked exploratory controls."""

import numpy as np
import pytest
from src.active_review import (
    BUDGETS,
    INTERMEDIATE,
    STRATEGIES,
    NAMES,
    Review,
    review_sequence,
    features,
    choose,
    consensus,
)
from scripts.al_report import check_trace, folds
from scripts.dro_report import read
from scripts.shot_report import SOURCES


def inputs(n=100):
    x = np.zeros((n, 278), dtype=np.float32)
    col = np.arange(n) % 2
    for start in (150, 214):
        x[np.arange(n), start + col] = 1
    z = {key: np.eye(32, dtype=np.float32)[col] for key in NAMES}
    p = np.zeros(n, int)
    valid = np.ones(n, bool)
    rank = np.column_stack([col, col]).astype(float)
    return x, z, p, valid, rank


def pool(n=20):
    return Review(*inputs(n))


@pytest.mark.parametrize("policy", STRATEGIES)
def test_label_budget_includes_every_answer(policy):
    a = pool()
    a.valid[0] = False
    for j in range(15):
        i = a.next(policy)
        assert i != 0 and i not in a.history
        a.observe(i, j % 6)
    assert a.next(policy) is None
    with pytest.raises(ValueError):
        a.observe(np.flatnonzero(a.labels < 0)[-1], 0)
    assert len(set(a.history)) == 15


def test_sequential_replay_and_rejection():
    a = pool()
    peaks = np.arange(20) * 100
    reviewed = []
    for j in range(15):
        i = a.next()
        label = "NSVFQX"[j % 6]
        assert review_sequence(pool(), peaks, reviewed, 15) == i
        reviewed.append((peaks[i], label))
        a.observe(i, j % 6)
        if j + 1 in BUDGETS:
            assert review_sequence(pool(), peaks, reviewed, j + 1) is None
    for bad in (reviewed[::-1], reviewed[:1] * 2, [(100000, "F")], [(0, "NO")]):
        with pytest.raises(ValueError):
            review_sequence(pool(), peaks, bad, 15)
    with pytest.raises(ValueError):
        review_sequence(pool(), peaks, reviewed, 5)


def test_empty_and_invalid_support():
    assert pool(0).next() is None
    a = pool()
    a.valid[1] = False
    for i, y in [(-1, 0), (1, 3), (20, 0), (0, 6), (0, -1), (0, 0.5)]:
        with pytest.raises(ValueError):
            a.observe(i, y)
    a.observe(0, 0)
    with pytest.raises(ValueError):
        a.observe(0, 3)
    with pytest.raises(ValueError):
        a.next("unsupported")
    *args, rank = inputs()
    rank[0] = np.nan
    with pytest.raises(ValueError):
        Review(*args, rank)


@pytest.mark.parametrize("exemplar", [False, True])
def test_query_protection_and_bounded_propagation(exemplar):
    x, z, p, valid, _ = inputs(250)
    a = pool(50)
    a.observe(1, 3)
    assert not a.pseudo()
    assert not len(features(a, x, z, p, valid, 53)["index"])
    a.observe(0, 0)
    a.observe(3, 3)
    pseudo = a.pseudo()
    assert all(len(ids) == 16 and not set(ids) & set(a.history) for ids in pseudo.values())
    p[53:57] = [1, 2, 3, 6]
    valid[57] = False
    vals = [features(a, x, z, p, valid, 53, semi=flag, exemplar=exemplar) for flag in (True, False)]
    assert vals[0]["propagated"] == [16, 16] and vals[1]["propagated"] == [0, 0]
    joint = consensus(*vals)
    np.testing.assert_array_equal(choose(joint, INTERMEDIATE), [59, 61, 63])
    with pytest.raises(ValueError):
        features(a, x, z, p, valid, 50)
    vals[1]["margin"][:] = -1
    assert not len(choose(consensus(*vals), INTERMEDIATE))
    with pytest.raises(ValueError):
        consensus(vals[0], dict(vals[1], index=np.array([])))


def test_matching_v_waveform_vetoes_exemplar():
    a = pool(20)
    a.observe(0, 0)
    a.observe(1, 3)
    a.observe(3, 2)
    v = features(a, *inputs()[:4], 23, exemplar=True)
    assert np.all(v["contrast"] <= 0)


def test_trace_rejects_repeated_or_late_answers():
    for path in ([(0, 1), (0, 1)], [(5, 3)], [(0, 6)]):
        with pytest.raises(AssertionError):
            check_trace(dict.fromkeys(STRATEGIES, path), 5)


def test_archived_patient_splits_and_protected_classes():
    folds()
    for db in SOURCES:
        for arm, d in read("al-guard-" + db).items():
            old = read("shot-" + db)
            base = old if db == "development" else old[arm]
            assert d["keys"] == base["keys"]
            for budget in BUDGETS:
                changes = np.asarray(d["models"][f"intermediate_{budget}"]["by_unit"])
                assert not changes[:, 0].any()
                assert np.all(changes.sum(1) <= 3)
                if budget == 5:
                    assert not changes[:, [1, 2, 4, 5]].any()
