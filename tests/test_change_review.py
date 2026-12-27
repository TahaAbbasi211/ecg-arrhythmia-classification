"""Check morphology boundaries, sequential updates and replay on training-disjoint patients."""

import numpy as np
import pytest
from scripts.dc_report import frozen, replay, report
from scripts.dro_report import read
from src.change_review import ask, change, pool, priority, review, neighbours, sequence, MODES


def test_multiscale_change_detects_a_step_and_ignores_flat_signals():
    w = np.zeros((80, 32))
    assert not change(w).any()
    w[40:, 0] = 1
    score = change(w)
    assert score[39] == score[40] == score.max() > 0.8
    assert score[0] == score[-1] == 0
    assert not change(w[:1]).any()
    w[1, 2] = np.nan
    with pytest.raises(ValueError):
        change(w)


def sample():
    wave = np.eye(32)[:6].copy()
    wave[2] = wave[0]
    scores = np.repeat(np.array([0.95, 1, 0.90, 0.85, 1, 0.3])[:, None], 4, axis=1)
    base = np.array([0, 1, 2, 0, 3, 0])
    return pool(base, scores, wave, np.zeros(len(base))), base, wave


def test_previous_answer_changes_next_peak_without_propagating_f():
    data, _, _ = sample()
    peaks = np.arange(6) * 180 + 120
    rule = frozen()["rule"]
    assert review(data, rule, "active", peaks, []) == (set(), 0)
    assert review(data, rule, "active", peaks, [(120, "F")]) == ({0}, 2)
    assert review(data, rule, "active", peaks, [(120, "N")]) == (set(), 3)
    assert review(data, rule, "static", peaks, [(120, "N")]) == (set(), 2)
    for invalid in [[(120, "F"), (120, "F")], [(300, "F")], [(120, "N"), (480, "F")], [(120, "")]]:
        with pytest.raises(ValueError):
            review(data, rule, "active", peaks, invalid)


def test_selectors_do_not_query_s_or_f_or_repeat_indices():
    d, base, wave = sample()
    near = neighbours(d, base, wave)
    assert set(d["ids"]) == {0, 2, 3, 5}
    assert near["2"] == [0]
    for name in MODES:
        ids = list(sequence(d, frozen()["rule"], name, near))
        assert not set(ids) & {1, 4}
        assert len(set(ids)) == len(ids) <= 5
    initial = priority(d, frozen()["rule"], "active")
    assert not np.isfinite(initial[-1])
    assert ask(d, initial, [(0, 3)] * 5, "active") is None


def test_no_eligible_candidates():
    d = pool(np.array([3, 1]), np.zeros((2, 4)), np.ones((2, 32)), np.zeros(2))
    assert review(d, frozen()["rule"], "sensitive", np.array([120, 240]), []) == (set(), None)


@pytest.mark.parametrize(
    "db,active,sensitive,extended",
    [
        ("svdb", 5, 6, 9),
        ("mitdb", 9, 9, 10),
        ("ltdb", 8, 8, 11),
        ("ltafdb", 0, 0, 0),
        ("nsrdb_trim", 3, 3, 3),
        ("slpdb", 1, 2, 2),
    ],
)
def test_patient_budgets_and_counts(db, active, sensitive, extended):
    r = report(db, frozen(), read("dc-neighbours")[db])
    assert r == read("dc-summary")[db]
    q = r["perfect_confirmation"]
    for k, n in (("active", active), ("sensitive", sensitive), ("extended", extended)):
        assert q[k]["correct"] == n
    for name, a in q.items():
        assert sum(a["by_request"]) == a["correct"]
        assert sum(a["budgets"]) == r["patients"]
        assert a["protected"] and a["precision_preserved"] and a["added_fp"] == 0
        if name != "extended":
            assert not sum(a["budgets"][6:])
    if db == "svdb":
        assert q["sensitive"]["low_teacher_hits"] == 4
        assert q["extended"]["outside_largest"] == 4
    if db == "slpdb":
        assert r["automatic"]["F"]["support"] == 4
        assert q["sensitive"]["hits"] == {"slp61": [3461, 3047]}


def test_inconsistent_neighbours_fail_closed():
    r = read("dc-svdb")["records"]["873"]
    extra = read("dc-neighbours")["svdb"]["records"]["873"]
    extra["answers"]["-1"] = 3
    with pytest.raises(ValueError):
        replay(r, extra, frozen()["rule"], "extended")
