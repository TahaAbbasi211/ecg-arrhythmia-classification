"""Check patient separation, metric training, replay and conservative decisions."""

import numpy as np
import pytest
from src.replay_metric import MODES, decide, design, load, score
from scripts.mr_report import report, read, DATABASES, controls


def test_replay_is_hard_within_each_patient_class():
    pytest.importorskip("torch")
    from scripts.mr_train import hard_pool, sampling

    y = np.repeat([0, 1, 2], 12)
    g = np.tile([0] * 8 + [1] * 4, 3)
    weights = sampling(y, g, True)
    hard, w = hard_pool(np.arange(len(y)), y, g, True)
    for c in range(3):
        for k in (0, 1):
            assert weights[(y == c) & (g == k)].sum() == pytest.approx(1 / 6)
            assert w[(y[hard] == c) & (g[hard] == k)].sum() == pytest.approx(1 / 6)
        assert set(hard[y[hard] == c] - 12 * c) == {6, 7, 11}


def test_morphology_penalizes_cross_class_lookalikes():
    torch = pytest.importorskip("torch")
    from scripts.mr_train import contrast

    z = torch.eye(4, requires_grad=True)
    y = torch.tensor([1, 1, 2, 2])
    g = torch.tensor([0, 1, 0, 1])
    w = torch.ones(4, 2, 1)
    loss = contrast(z, y, g, w)
    assert loss > contrast(z, y, g, w, False)
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_checkpoints_match_patient_partitions():
    cfg, models = load()
    folds = read("ha-frozen")["folds"]
    assert len(models) == len(MODES)
    for name, model in cfg["models"].items():
        keys = []
        for split in model["folds"]:
            for k in split["heldout"]:
                assert folds[k] == split["fold"]
                keys.append(k)
            assert bool(split["replayed"]) == (name not in ("ce_only", "no_replay"))
        assert sorted(keys) == sorted(folds)
    assert not set(folds).intersection("mitdb-" + k for k in read("cp-mitdb")["groups"]["full"])


def test_blind_models_and_unchanged_decisions():
    a = np.ones((5, 307), np.float32)
    b = a.copy()
    b[:, :29] = 0
    np.testing.assert_array_equal(design(a, True), design(b, True))
    assert not np.array_equal(design(a), design(b))
    p = np.array([0, 1, 2, 3, 3])
    base = np.array([0, 1, 2, 3, 6])
    ids, ev, probs = score(a[:, 29:], p, np.ones(5, bool), a[:, :2], base, load()[1])
    assert ids.tolist() == [2, 3] and ev.shape == (2, 3 + 2 * len(MODES))
    assert ((probs >= 0) & (probs <= 1)).all()


def test_selective_decisions_preserve_abstentions_and_break_ties():
    cfg = read("mr-frozen")
    ids = np.arange(6)[::-1]
    p = np.full(6, 2)
    ev = np.ones((6, 3 + 2 * len(MODES)))
    assert decide(ids, p, ev, cfg) == {0: 3, 1: 3, 2: 3}
    ev[:, 5] = 0
    assert not decide(ids, p, ev, cfg)
    ev[:, -4:] = 0
    assert set(decide(ids, np.full(6, 3), ev, cfg, "triage").values()) == {6}
    assert not decide(ids, np.full(6, 3), ev, cfg, "sparse")
    assert decide(ids[:1], np.array([3]), ev[:1], cfg, "sparse") == {5: 6}
    with pytest.raises(ValueError):
        decide(ids, np.full(6, 6), ev, cfg)
    with pytest.raises(ValueError):
        decide(np.zeros(6), p, ev, cfg)


@pytest.mark.parametrize("db", (*DATABASES, "ltstdb"))
def test_auditable_per_patient_metric_replay(db):
    result = report(db)
    assert result == read("mr-summary")[db]
    for r in result.values():
        for name, m in r["methods"].items():
            b = r["before"]
            assert b["confusions"] - m["after"]["confusions"] == m["fewer_errors"]
            assert m["after"]["N"] == b["N"] and m["after"]["S"] == b["S"]
            if name not in ("triage", "sparse"):
                assert m["referred"] == 0
        if db == "ltdb":
            assert not r["methods"]["paired"]["protected"]
        sparse = r["methods"]["sparse"]
        assert sparse["protected"] and sparse["precision"]
        assert not sparse["lost_V"] and not sparse["lost_F"]
        if db == "svdb":
            assert sparse["referred_V"] == 2 and sparse["corrected"] == 0 and not sparse["success"]
        if db == "ltstdb" and r["patients"] == 19:
            assert sparse["corrected"] == 1 and sparse["success"] and sparse["outside_largest"] == 0


def test_extra_negative_controls_are_separate():
    arms = controls()
    assert arms == read("mr-summary")["controls"]
    for r in arms.values():
        assert r["before"]["F"]["support"] == 0
        assert r["methods"]["sparse"]["after"] == r["before"]
