import numpy as np
import pytest
from src.frec_policy import NAMES, signals, variants, revise
from scripts.frec_metrics import measure, update


def test_recovery_requires_local_support_and_preserves_non_normal_calls():
    labels = np.array([0] * 4 + [3] * 3 + [1, 2, 4, 6])
    x = np.zeros((len(labels), 114))
    x[3:7] = 1
    scores = np.zeros((len(labels), 2))
    scores[3:] = 0.99
    data = signals(x, labels, {k: scores for k in NAMES})
    rule = (0.25, 0.2, 0.08)
    m = variants(data, 360, rule)["recovery"]
    assert np.flatnonzero(m).tolist() == [3]
    assert not variants(data, 128, rule)["recovery"].any()
    assert variants(data, 128, rule)["all_rates"].sum() == 1
    assert (revise(labels, m) == 3).sum() == 4
    with pytest.raises(ValueError):
        revise(labels, ~m)
    labels[6] = 6
    sparse = signals(x, labels, {k: scores for k in NAMES})
    assert not variants(sparse, 360, rule)["recovery"].any()


def test_only_normal_column_can_feed_fusion():
    old = np.eye(6, 7, dtype=int) * 10
    old[3, 0] = 4
    m = np.array([1, 0, 0, 2, 0, 0])
    result = measure(old, m)
    assert result["lost_N"] == 1 and result["F"]["recall"] == 12 / 14
    assert result["N"]["recall"] == 0.9
    with pytest.raises(ValueError):
        update(old, m * 4)


def test_attention_and_losses():
    torch = pytest.importorskip("torch")
    from src.f_recall import Recovery, inputs, weights

    rng = np.random.default_rng(42)
    w, x = inputs(rng.normal(size=(10, 200)), rng.normal(size=(10, 114)))
    for attention in [True, False]:
        net = Recovery(attention)
        f, c, g, a = net(torch.as_tensor(w), torch.as_tensor(x))
        torch.testing.assert_close(a.sum(1), torch.ones(10))
        if not attention:
            torch.testing.assert_close(a, torch.full_like(a, 1 / 12))
        (f.mean() + c.mean() + g.mean()).backward()
        assert (net.energy.weight.grad is not None) == attention
    y = np.tile(np.arange(5), 2)
    np.testing.assert_allclose(
        np.bincount(y, weights=weights(y, np.arange(10))), [0.52, 0.04, 0.16, 0.24, 0.04]
    )


def test_exploratory_support_gate():
    from src.frec_policy import combine

    old = np.array([0] * 94 + [2] * 5 + [3])
    first, second = np.arange(100) == 0, np.arange(100) == 1
    masks = dict(single=first, recovery=second, strict=np.zeros(100, bool), loose=first)
    result = combine(old, masks)
    assert result["combined"].sum() == 2 and result["corroborated"].sum() == 1
    old[-1] = 0
    assert not combine(old, masks)["combined"].any()


def test_archived_folds_and_recovery():
    import json
    from scripts.frec_report import audit
    from src.research import REPORT

    for name in NAMES:
        rows = json.loads((REPORT / f"frec-{name}.json").read_text())["folds"]
        patients = set(rows[-1]["train"])
        assert len(patients) == 54
        held = []
        for row in rows[:-1]:
            train, test = set(row["train"]), set(row["test"])
            assert not train & test and train | test == patients
            held.extend(test)
        assert sorted(held) == sorted(patients)
    cfg = json.loads((REPORT / "frec-frozen.json").read_text())
    for db in cfg["cohorts"]:
        result = audit(db, cfg)
        assert result["models"]["combined"]["lost_N"] == 0
        assert result["models"]["combined"]["extra_false_F"] == 0
