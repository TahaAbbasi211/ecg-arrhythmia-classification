from types import SimpleNamespace
import numpy as np
import pytest
from scripts.mlf_external import decode
from scripts.mlf_report import audit, external, read
from src.mlf_policy import NAMES, decisions, limit


def test_212_signed_nibbles_channels_and_missing():
    raw = bytes([0xFF, 0x7F, 0xFF, 0x00, 0x08, 0x04, 0, 0xF0, 0xFE])
    h = SimpleNamespace(n_sig=3, baseline=[0, 1, 0], adc_gain=[1, 2, 1])
    np.testing.assert_allclose(decode(raw, h), [[-1, 1023, np.nan], [4, -0.5, -2]])


def test_dual_rule_protects_prior_decisions_and_caps_by_record():
    p = np.array([0] * 9 + [1, 2, 3, 4, 6])
    values = np.ones(len(p))
    quality = values.astype(bool)
    quality[0] = False
    groups = np.arange(len(p)) // 5
    scores = {k: values.copy() for k in NAMES}
    rule = read("frozen")["rule"]

    def run(fs=250):
        return decisions(p, quality, values, values, scores, rule, fs, groups)[0]

    assert np.flatnonzero(run()["fusion"]).tolist() == [1, 2, 3, 5, 6, 7]
    assert not any(m.any() for m in run(128).values())
    for m in run().values():
        assert not m[0] and not p[m].any()
    scores["pooled"][1] = 0
    assert not run()["fusion"][1] and run()["attention_only"][1]
    scores["replicate"][2] = np.nan
    with pytest.raises(ValueError):
        run()
    assert limit(np.ones(4, bool), np.array([0.1, 0.4, 0.3, 0.2])).tolist() == [False, True, True, True]


def test_encoder_quality_and_controls():
    torch = pytest.importorskip("torch")
    from src.multilead import inputs, reliable, Fusion, balance_f

    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 10, 200)).astype(np.float32)
    assert reliable(a, b).all()
    assert not reliable(a, -2 * a).any() and not reliable(a, b * 0).any()
    x = np.zeros((len(a), 114))
    with pytest.raises(ValueError):
        inputs(a, b[:-1], x)
    w, features = inputs(a, b, x)
    assert w.shape == (10, 2, 8, 24) and features.shape == (10, 150)
    w = torch.tensor(w, requires_grad=True)
    for mode in ("cross", "mono", "pooled"):
        net = Fusion(mode).eval()
        out = net(w, torch.tensor(features))
        w.grad = None
        out[:, 3].sum().backward()
        grad = w.grad
        assert bool(grad[:, 1].abs().sum() > 0) == (mode != "mono")
        assert bool(net.qkv.weight.grad[:32].abs().sum() > 0) == (mode == "cross")
    mass = balance_f(np.ones(5), np.array([0, 3, 3, 3, 3]), np.array([0, 1, 2, 2, 2]))
    np.testing.assert_allclose(mass, [1, 2, 2 / 3, 2 / 3, 2 / 3])


def test_absent_auxiliary_lead_preserves_labels():
    pytest.importorskip("torch")
    from scripts.mlf_evaluate import infer

    p = np.array([0, 0, 2, 3, 6])
    masks, _, valid = infer(np.zeros((5, 200)), None, np.zeros((5, 114)), p, 250, (read("frozen"), {}))
    assert not valid.any() and not any(m.any() for m in masks.values())


def test_independent_folds_and_patient_sensitivity():
    dev = read("development")
    patients = set(dev["keys"])
    assert len(patients) == 54 and audit(dev)["models"]["fusion"]["gained_F"] == 5
    for name in (*NAMES, "sensitivity", "equal"):
        data = read(name)
        rows = data["folds"]
        if name in NAMES:
            assert set(rows[-1]["train"]) == patients
            rows = rows[:-1]
            group = patients
        else:
            assert data["result"]["reference_cm"] == dev["without_208"]["reference_cm"]
            group = patients - set(data["removed"])
            assert len(group) == 53
            audit(data["result"])
        seen = []
        for row in rows:
            train, test = set(row["train"]), set(row["test"])
            assert not train & test and train | test == group
            seen.extend(test)
        assert sorted(seen) == sorted(group)


def test_replay_inventories_and_metrics():
    for db, n in (("ltstdb", 80), ("sddb", 10), ("mitdb", 21)):
        arms = external(db)
        assert arms["full" if db == "mitdb" else "first"]["units"] == n
        for arm in arms.values():
            assert not arm["models"]["fusion"]["affected"]
        if db != "mitdb":
            extra = external(db, True)["remaining"]
            assert extra["positive"] > 0
            assert not extra["models"]["fusion"]["affected"]
            assert extra["models"]["cross"]["gained_F"] == int(db == "ltstdb")
            assert arms["enriched"]["models"]["cross"]["gained_F"] == int(db == "sddb")
            assert all(a["models"]["cross"]["lost_N"] == 0 for a in (*arms.values(), extra))
