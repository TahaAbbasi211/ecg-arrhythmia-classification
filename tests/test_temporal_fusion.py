"""Tests for F ranking, timeline boundaries, manual verification and parent preservation."""

import numpy as np
import pytest
from scripts.mt_report import frozen, read, report
from src.mt_policy import backlog, choose, confirmed, MODES


def test_queue_reservations_exclusions_and_ties():
    base = np.array([1, 3, 0, 0, 0, 0, 2, 6, 6, 6])
    raw = np.ones((len(base), len(MODES)))
    z = np.zeros((len(base), 10))
    q = choose(base, raw, z, read("mt-frozen"))
    assert q["mixed"].tolist() == [7, 8, 6, 2, 3]
    assert backlog(q).tolist() == [7, 8, 9, 2, 3]
    assert not len(q["automatic"])
    raw[0, 2] = np.nan
    with pytest.raises(ValueError):
        choose(base, raw, z, read("mt-frozen"))


def test_only_verified_f_changes():
    peaks = np.array([150, 300, 450])
    assert confirmed(peaks, [1, 2], []) == set()
    assert confirmed(peaks, [1, 2], [(300, "V"), (450, "F")]) == {2}
    for bad in [[(150, "F")], [(300, "F"), (300, "N")], [(450, "FF")]]:
        with pytest.raises(ValueError):
            confirmed(peaks, [1, 2], bad)


def test_no_cross_record_context():
    torch = pytest.importorskip("torch")
    from src.temporal_fusion import context, WIDTH

    g = np.repeat([0, 1], [9, 73])
    pool, windows = context(np.broadcast_to(g[:, None], (len(g), WIDTH)).astype("f"), g)
    assert windows.shape == (len(g), 13)
    assert torch.all(pool[windows] == torch.tensor(g)[:, None, None])


def test_prototype_is_cross_fitted():
    pytest.importorskip("torch")
    from src.temporal_fusion import prototypes, unit, features

    w = unit(np.random.default_rng(16).normal(size=(30, 32)))
    z = prototypes(w, np.ones(30))
    w[2::2] *= -1
    np.testing.assert_array_equal(z[0], prototypes(w, np.ones(30))[0])
    x = features(np.zeros((1, 200)), np.zeros((1, 84)))
    assert np.isfinite(x).all() and (x[:, -10:] == 0).all()


def test_rare_class_weight_and_easy_example_suppression():
    torch = pytest.importorskip("torch")
    from src.temporal_fusion import balanced_focal

    logits = torch.zeros((3, 2), requires_grad=True)
    with torch.no_grad():
        logits[2, 1] = 6.0
    loss = balanced_focal(logits, torch.tensor([0, 1, 1]), torch.tensor([1000, 10]))
    loss.backward()
    g = logits.grad.abs()[:, 0]
    assert g[1] > g[0] > g[2] > 0


@pytest.mark.parametrize("db,hits,exploratory", [("svdb", 2, 5), ("mitdb", 6, 9), ("ltdb", 7, 6)])
def test_patient_replay(db, hits, exploratory):
    r = report(db, *frozen())
    assert r == read("mt-summary")[db]
    assert r["automatic"]["automatic"]["after"] == r["before"]
    assert r["automatic"]["confidence_only"]["added_fp"] > 0
    sim = r["perfect_confirmation"]
    assert sim["mixed"]["5"]["correct"] == hits
    assert sim["backlog"]["5"]["correct"] == exploratory
    for budgets in sim.values():
        for n, b in budgets.items():
            assert b["selected"] <= r["patients"] * int(n)
            assert b["protected"] and b["precision_preserved"] and not b["added_fp"]
    if db == "svdb":
        assert sim["backlog"]["5"]["outside_largest"] == 3
        assert sim["backlog_single"]["3"]["correct"] == 5
