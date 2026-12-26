import numpy as np
import pytest

from scripts.vft_metrics import comparison, matrix, summary, verify
from src.vft_decision import revise, variants


def test_vf_routing_is_bidirectional_and_preserves_every_other_label():
    base = np.array([0, 1, 2, 3, 4, 2, 3])
    vf = np.eye(5)[base]
    p = np.array([1.0, 0.0, 0.99, 0.01, 0.0, 0.55, 0.45])
    out = revise(vf, p, (0.15, 0.85, 0))
    np.testing.assert_array_equal(out, [0, 1, 3, 2, 4, 2, 3])
    np.testing.assert_array_equal(vf.argmax(1), base)
    np.testing.assert_array_equal(revise(vf, p, (0.0, 1.0, 0.5)), base)
    with pytest.raises(ValueError):
        revise(vf, p, (0.7, 0.3, 0))
    with pytest.raises(ValueError):
        revise(vf, p * np.nan, (0.1, 0.9, 0.5))


def test_seed_average_ignores_control():
    p = variants(dict(cnn=np.ones(3), sequence=np.full(3, 0.1), replicate=np.full(3, 0.5)))
    np.testing.assert_allclose(p["hybrid"], 0.3)


def test_support_includes_rejected_and_missed_beats_but_not_q():
    y = np.array([0, 1, 2, 2, 3, 3, 3, 4, 5])
    base = np.array([0, 1, 3, 2, 4, 2, 3, 2, 3])
    new = np.array([0, 1, 2, 2, 4, 3, 3, 2, 3])
    a, b = [matrix(y, p, np.array([1, 0, 1, 1])) for p in (base, new)]
    r = comparison(a, b)
    assert r["delta"] == -2 and r["F"]["recall"] == 0.5
    assert r["F"]["precision"] == pytest.approx(2 / 3)
    assert r["V"]["predicted"] == 2
    assert summary(a)["N"] == r["N"] and summary(a)["S"] == r["S"]
    b[0, 0] -= 1
    b[0, 3] += 1
    with pytest.raises(AssertionError):
        verify(a, b)


def test_sequence_mask_respects_even_repeated_record_ids():
    pytest.importorskip("torch")
    from src.vf_sequence import neighborhoods

    rec = np.array([0, 0, 0, 1, 0, 0])
    ix, mask = neighborhoods(rec, 3)
    assert not mask[:, 3].any()
    assert mask[3].sum() == 6 and set(ix[2]) == {0, 1, 2}
    assert set(ix[4]) == {4, 5}


def test_padded_values_are_ignored_and_cached_encoder_matches():
    torch = pytest.importorskip("torch")
    from src.vf_sequence import COLUMNS, PairNet, neighborhoods, predict

    torch.manual_seed(42)
    net = PairNet(True).eval()
    w = torch.randn(11, 2, 96)
    x = torch.randn(11, len(COLUMNS))
    rec = np.array([0] * 8 + [1] * 3)
    ix, mask = neighborhoods(rec, 3)
    m = torch.from_numpy(mask)
    with torch.inference_mode():
        b = w[ix]
        before = net(b, x[ix], m)
        b[m] = 1000
        torch.testing.assert_close(before, net(b, x[ix], m))
        state = dict(mean=torch.zeros(x.shape[1]), std=torch.ones(x.shape[1]))
        pred = predict(net, state, w.numpy(), x.numpy(), rec, np.arange(11))
        np.testing.assert_allclose(pred, before.sigmoid().numpy(), atol=2e-6)


def test_training_rejects_context_across_folds():
    pytest.importorskip("torch")
    from src.vf_sequence import train, COLUMNS

    with pytest.raises(ValueError, match="Cross-fold"):
        train(
            np.ones((4, 2, 96), np.float32),
            np.ones((4, len(COLUMNS)), np.float32),
            np.zeros(4, int),
            np.array([2, 3, 2, 3]),
            np.array(["a", "a", "b", "b"]),
            np.array([True, True, False, False]),
            True,
            42,
        )


def test_replay_preserves_n_and_s_in_each_unit_and_reconstructs_all_models():
    import json
    from scripts.vft_report import NAMES, audit
    from src.research import REPORT

    freeze = json.loads((REPORT / "vft-frozen.json").read_text())
    assert set(NAMES) == set(freeze["retrospective"])
    for db in NAMES:
        replay = json.loads((REPORT / f"vft-{db}.json").read_text())
        assert replay["primary"] == freeze["primary"]
        assert set(replay["models"]) == set(freeze["rules"]) | {"cnn_same_rule", "unanimous"}
        result = audit(replay)
        for k in "NS":
            assert result["reference"][k] == result["primary"][k]


def test_development_folds_hold_out_each_patient_exactly_once():
    import json
    from src.research import REPORT

    for name in ("cnn", "sequence", "replicate"):
        folds = json.loads((REPORT / f"vft-{name}.json").read_text())["folds"]
        subjects = set(folds[-1]["train"])
        held_out = []
        for fold in folds[:-1]:
            assert set(fold["train"]).isdisjoint(fold["test"])
            assert set(fold["train"]).union(fold["test"]) == subjects
            held_out.extend(fold["test"])
        assert sorted(held_out) == sorted(subjects)
