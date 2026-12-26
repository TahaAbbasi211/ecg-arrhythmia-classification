import numpy as np
import pytest
from src.vfs_policy import MODELS, flag, route, revise
from scripts.vfs_metrics import reviewed, measure


def test_mask_is_shared_and_reversal_has_correct_sign():
    torch = pytest.importorskip("torch")
    from src.vf_ssl import mask, reverse, cross_patient

    w = torch.ones(5, 2, 96)
    out, m = mask(w, torch.Generator().manual_seed(7))
    assert torch.equal(out == 0, m) and torch.equal(m[:, 0], m[:, 1])
    assert (m.sum(2) == 32).all()
    z = torch.eye(3, requires_grad=True)
    b = reverse(z, 0.2)
    assert torch.equal(b, z)
    b.sum().backward()
    torch.testing.assert_close(z.grad, torch.full_like(z, -0.2))
    y = torch.tensor([0, 0, 1])
    assert cross_patient(z, y, torch.arange(3)).item() == 1
    assert cross_patient(z, y, y).item() == 0


def test_only_f_calls_enter_review_and_rate_guard():
    labels = np.array([0, 1, 2, 3, 4, 3])
    scores = {
        name: np.array([[0.2, 0.1, 0.7], [0.5, 0.49, 0.01]])
        if name.startswith("tri_")
        else np.array([0.1, 0.1])
        for name in MODELS
    }
    rule = (0.25, 0.1)
    np.testing.assert_array_equal(revise(labels, flag(scores, 360, rule)["review"]), [0, 1, 2, 6, 4, 3])
    assert not flag(scores, 128, rule)["review"].any()
    assert flag(scores, 128, rule)["all_rates"].any()
    with pytest.raises(ValueError):
        route(labels, np.zeros_like(labels), 360)
    scores["full"][0] = np.nan
    with pytest.raises(ValueError):
        flag(scores, 360, rule)


def test_referral_is_still_a_miss_and_never_credited_as_correct():
    cm = np.eye(6, dtype=int) * 10
    cm[2, 3] = 2
    n = np.array([0, 0, 1, 1, 0, 0])
    after = reviewed(cm, n)
    np.testing.assert_array_equal(after[:, :3], cm[:, :3])
    np.testing.assert_array_equal(after[:, 6], n)
    assert measure(cm, n)["F"]["recall"] == 0.9
    with pytest.raises(ValueError):
        reviewed(cm, n * 3)


def test_saved_folds_and_replay():
    import json
    from scripts.vfs_report import audit
    from src.research import REPORT

    for name in MODELS:
        log = json.loads((REPORT / f"vfs-{name}.json").read_text())
        rows = log["folds"]
        patients = set(rows[-1]["train"])
        assert len(patients) == 54
        held = []
        for i, row in enumerate(rows[:-1]):
            train, test = set(row["train"]), set(row["test"])
            assert not train & test and train | test == patients
            if i < 4:
                held.extend(test)
        assert sorted(held) == sorted(patients)
        for row in rows:
            if log["options"]["ssl"]:
                assert row["reconstruction"]["last"] < row["reconstruction"]["first"]
    cfg = json.loads((REPORT / "vfs-frozen.json").read_text())
    for db in cfg["cohorts"]:
        result = audit(db, cfg)
        assert result["models"]["review"]["lost"] == 0


def test_small_training_roundtrip():
    torch = pytest.importorskip("torch")
    from src.vf_ssl import train, predict, restore

    rng = np.random.default_rng(42)
    w = rng.normal(size=(24, 2, 96)).astype("float32")
    x = rng.normal(size=(24, 22)).astype("float32")
    y = np.tile([0, 2, 3, 5], 6)
    subjects = np.repeat(np.arange(6), 4)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for tri in [False, True]:
            state = train(w, x, y, subjects, tri=tri, align=tri, steps=2, epochs=1)
            p, z = predict(restore(state), state, w, x)
            assert z.shape == (24, 24) and np.isfinite(z).all()
            assert p.shape == ((24, 3) if tri else (24,))
            assert ((p >= 0) & (p <= 1)).all()
    finally:
        torch.set_num_threads(threads)
