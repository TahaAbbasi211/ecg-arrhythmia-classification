"""Tests for deferred review, information gain, protection and cost accounting."""

import numpy as np
import pytest
from src.bayesian_review import (
    information,
    posterior,
    schedule,
    replay,
    decide,
    horizon,
    make_pool,
    ventricular_matches,
)
from src.shot_policy import NAMES
from scripts.bal_report import check_path, check_changes
from scripts.dro_report import read
from scripts.shot_report import SOURCES


def inputs(n=100):
    x = np.zeros((n, 278), np.float32)
    pattern = np.arange(n) % 2
    for i in (150, 214):
        x[np.arange(n), i + pattern] = 1
    z = {k: np.eye(32, dtype=np.float32)[pattern] for k in NAMES}
    scores = np.full((n, 2), 0.6)
    return x, z, np.zeros(n, int), np.ones(n, bool), scores


def test_information_uniform_symmetry_and_concentration():
    assert information(1, 1) == pytest.approx(np.log(2) - 0.5)
    assert 0 < information(10, 20) < information(1, 2)
    assert information(1, 2) == pytest.approx(information(2, 1))
    with pytest.raises(ValueError):
        information(0, 1)


def test_posterior_uses_morphology_and_counts_negatives():
    pool = make_pool(*inputs(), 20)
    pool.observe(0, 3)
    pool.observe(1, 5)
    a, b, u = posterior(pool, np.array([2, 3]))
    assert a[0] > a[1] and b[0] < b[1]
    np.testing.assert_allclose(u, 0)
    a, b, _ = posterior(pool, np.array([2, 3]), False)
    assert a[0] == a[1] and b[0] == b[1]


def test_nested_seed_and_late_anchor():
    args = inputs()
    answers = iter([0, 5, 4, 0, 2, 3])
    path, reason, pending = schedule(*args, lambda _: next(answers), cost=0)
    assert len(path) == 6 and reason == "supported" and pending is None
    assert path[-1][2] == 1 and 20 <= path[-1][0] < 26
    peaks = np.arange(100) * 10
    reviewed = []
    for i, y, _, _ in path:
        assert replay(*args, peaks, reviewed, cost=0) == (i, {}, None)
        reviewed.append((peaks[i], "NSVFQX"[y]))
    pending, changes, begin = replay(*args, peaks, reviewed, cost=0)
    assert pending is None and begin == 29 and all(i >= begin for i in changes)
    with pytest.raises(ValueError):
        replay(*args, peaks, reviewed[::-1], cost=0)
    with pytest.raises(ValueError):
        replay(*args, peaks, reviewed + [(990, "N")], cost=0)


def test_no_lookahead_and_no_extra_labels():
    args = inputs()
    path, reason, _ = schedule(*args, lambda _: 0, cost=0)
    assert len(path) == 15 and reason == "limit"
    assert [r[2] for r in path[5:]] == list(range(1, 11))
    args[-1][horizon(100, 3) :] = 0
    args[0][horizon(100, 3) :] = 100
    assert schedule(*args, lambda _: 0, cost=0)[0][:8] == path[:8]
    path, reason, _ = schedule(*args, lambda _: 0, cost=1.0)
    assert len(path) == 5 and reason == "exhausted"
    assert not len(decide(*args, path)[0])
    assert schedule(*inputs(0), lambda _: 0) == ([], "exhausted", None)


@pytest.mark.parametrize(
    "settings", [dict(cost=-0.1), dict(limit=15.1), dict(limit=4), dict(mode="invalid")]
)
def test_bad_policy(settings):
    with pytest.raises(ValueError):
        schedule(*inputs(), lambda _: 0, **settings)


def test_corroboration_checks_both_rankers_and_prior():
    args = inputs()
    path = [[0, 0, 0, 0.0], [21, 3, 1, 0.2]]
    args[2][29:32] = [1, 2, 3]
    args[3][33] = False
    args[-1][35, 0] = 0.49
    changes, begin = decide(*args, path, corroborate=True)
    assert begin == 29
    np.testing.assert_array_equal(changes, [37, 39, 41])
    args[-1][-1, 0] = np.nan
    with pytest.raises(ValueError):
        schedule(*args, lambda _: 0)


def test_report_rejects_reuse_and_early_changes():
    with pytest.raises(AssertionError):
        check_path(dict(path=[[0, 0, 0, 0]] * 5), 100, {}, [[0, 0]] * 5)
    with pytest.raises(AssertionError):
        check_changes(dict(changes=[[20, 3]]), 29, 100, 1, [0, 0, 0, 1, 0, 0])


def test_ventricular_correction_needs_both_labels_and_rankers():
    args = inputs()
    path = [[0, 0, 0, 0], [1, 2, 0, 0]]
    args[2][:] = 3
    args[-1][:] = 0.1
    args[-1][23, 1] = 0.51
    args[3][25] = False
    args[2][27] = 0
    ids = ventricular_matches(*args, path, 23)
    np.testing.assert_array_equal(ids, np.arange(29, 49, 2))
    for sub in (path[:1], path[1:]):
        assert not len(ventricular_matches(*args, sub, 23))
    with pytest.raises(ValueError):
        ventricular_matches(*args, path, 4)
    assert not len(ventricular_matches(*args, path, 23, strict=True))
    assert not len(ventricular_matches(*args, [*path, [3, 3, 0, 0]], 23))


def test_archived_follow_up_and_primary_outcomes():
    for db in SOURCES:
        for arm, d in read("bal-follow-" + db).items():
            m = d["models"]["adaptive"]
            assert m["lost_N"] == m["extra_false_F"] == m["ignored"] == 0
            assert 5 * len(d["keys"]) <= m["labels"] <= 15 * len(d["keys"])
    assert read("bal-ltstdb")["remaining"]["models"]["adaptive"]["lost_N"] == 1
    assert read("bal-follow-svdb")["full"]["models"]["adaptive"]["benefit"] == 1
    assert read("bal-follow-ltdb")["full"]["models"]["adaptive"]["recovered"] == 6
