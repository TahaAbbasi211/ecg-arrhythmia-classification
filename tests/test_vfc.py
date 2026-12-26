import json

import numpy as np
import pytest

from src.vfc_policy import decisions


def test_seeds_must_agree_and_can_only_swap_v_and_f():
    labels = np.array([0, 1, 2, 2, 3, 3, 4])
    vf = np.eye(5)[labels] * 0.6 + 0.08
    a = np.array([0.99, 0.99, 0.99, 0.99, 0.00001, 0.001, 0.1])
    b = np.array([0.99, 0.99, 0.99, 0.01, 0.001, 0.99, 0.1])
    out = decisions(vf, dict(full=a, replicate=b), (0.025, 0.85, 1))
    np.testing.assert_array_equal(out["agreement"], [0, 1, 3, 2, 2, 3, 4])
    np.testing.assert_array_equal(out["v_only"], [0, 1, 2, 2, 2, 3, 4])
    assert all((pred[[0, 1, 6]] == labels[[0, 1, 6]]).all() for pred in out.values())
    np.testing.assert_array_equal(vf.argmax(1), labels)


def test_adaptation_handles_constant_channels_and_gain():
    pytest.importorskip("torch")
    from src.vf_contrast import descriptors, FIELDS

    x = np.arange(1, 21, dtype=np.float32)[:, None] * np.ones((20, 114), dtype=np.float32)
    x[:, 0] = 1
    a = descriptors(x)[:, len(FIELDS) :]
    assert np.isfinite(a).all() and (a[:, 0] == 0).all()
    np.testing.assert_allclose(a, descriptors(x * 2)[:, len(FIELDS) :])
    np.testing.assert_array_equal(descriptors(x[:1])[:, len(FIELDS) :], 0)
    with pytest.raises(ValueError):
        descriptors(x * np.nan)


def test_mining_preserves_class_mass_and_uses_only_v():
    pytest.importorskip("torch")
    from src.vf_contrast import mine

    y = np.array([3, 2, 2, 3, 2])
    w = np.array([0.1, 0.2, 0.3, 0.2, 0.2])
    result, hard = mine(y, w, np.array([0.1, 0.8, 0.2]))
    np.testing.assert_array_equal(hard, [2])
    assert result[y == 2].sum() == pytest.approx(0.7) and result[2] > w[2]
    np.testing.assert_array_equal(result[y == 3], w[y == 3])
    with pytest.raises(ValueError):
        mine(y, w, np.ones(5))


def test_contrast_uses_other_patients_as_positives():
    torch = pytest.importorskip("torch")
    from src.vf_contrast import contrastive

    y = torch.tensor([0, 0, 1, 1])
    subjects = torch.tensor([0, 1, 0, 1])
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True)
    good = contrastive(z, y, subjects)
    bad = contrastive(z[[0, 2, 1, 3]], y, subjects)
    assert good < bad
    empty = contrastive(z, y, torch.zeros_like(y))
    assert empty.item() == 0
    (empty + good).backward()
    assert torch.isfinite(z.grad).all()


def test_no_pair_returns_parent_without_any_scores():
    pytest.importorskip("torch")
    from scripts.vfc_evaluate import infer
    from src.vf_contrast import Encoder, FIELDS
    import torch

    model = Encoder().eval()
    state = dict(mean=torch.zeros(len(FIELDS) * 2), std=torch.ones(len(FIELDS) * 2), adaptive=True)
    bundle = ({"rule": [0.025, 0.85, 1]}, dict(full=(model, state), replicate=(model, state)))
    labels = np.array([0, 1, 4])
    pred, ids, _ = infer(np.eye(5)[labels], np.ones((3, 200)), np.ones((3, 114)), bundle)
    assert len(ids) == 0
    for p in pred.values():
        np.testing.assert_array_equal(labels, p)


def test_archived_replay_reconstructs_both_comparators_and_every_protected_metric():
    from scripts.vfc_report import summarize, NAMES
    from src.research import REPORT

    cfg = json.loads((REPORT / "vfc-frozen.json").read_text())
    assert set(cfg["cohorts"]) == set(NAMES)
    archived = json.loads((REPORT / "vfc-summary.json").read_text())
    for db in NAMES:
        result = summarize(db, cfg)
        assert result == archived[db]
        for label in "NS":
            assert result["reference"][label] == result["agreement"][label] == result["hybrid"][label]


def test_training_subjects_disjoint_and_mining_fold_local():
    from scripts.vfc_freeze import NAMES
    from src.research import REPORT

    # Seven development patients have no matched V/F centers but still supply test predictions.
    population = json.loads((REPORT / "vft-sequence.json").read_text())["folds"]
    for name in NAMES:
        data = json.loads((REPORT / f"vfc-{name}.json").read_text())
        eligible = set(data["folds"][-1]["train"])
        held_out = []
        for row, split in zip(data["folds"], population, strict=True):
            assert row["test"] == split["test"]
            assert set(row["train"]) == eligible.intersection(split["train"])
            assert set(row["train"]).isdisjoint(row["test"])
            held_out.extend(row["test"])
            mined = [i for i, step in enumerate(row["history"]) if "hard" in step]
            assert mined == ([2, 5, 8] if data["options"]["mining"] else [])
            for i in mined:
                assert row["history"][i]["hard"] == row["counts"][2] // 10
        assert sorted(held_out) == sorted(population[-1]["train"])
