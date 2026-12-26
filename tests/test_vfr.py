import json
import numpy as np
import pytest
from src.research import REPORT
from src.vfr_policy import correct


def test_multirate_requires_both_seeds_and_preserves_every_other_class():
    base = np.array([0, 1, 2, 2, 3, 3, 4])
    vf = np.eye(5)[base] * 0.6 + 0.08
    a = np.array([0.99, 0.99, 0.99, 0.99, 0.001, 0.001, 0.001])
    b = np.array([0.99, 0.99, 0.99, 0.01, 0.001, 0.5, 0.5])
    out = correct(base, vf, a, b, (0.05, 0.95, 0))
    np.testing.assert_array_equal(out, [0, 1, 3, 2, 2, 3, 4])
    np.testing.assert_array_equal(correct(base, vf, a, b, (0, 1, 0)), base)
    np.testing.assert_array_equal(correct(base, vf, a, b, (0.05, 1, 0)), [0, 1, 2, 2, 2, 3, 4])
    with pytest.raises(ValueError):
        correct(np.zeros_like(base), vf, a, b, (0.05, 1, 0))
    with pytest.raises(ValueError):
        correct(base, vf, a, b, (0.95, 0.05, 1))


def test_downsampling_preserves_alignment_and_attenuates_high_frequency():
    pytest.importorskip("torch")
    from src.vf_multirate import recording, degrade, RATES

    t = np.arange(200) / 360
    b = np.stack([np.sin(2 * np.pi * 100 * t), np.exp(-(((np.arange(200) - 90) / 6) ** 2))])
    for rate in RATES:
        down = degrade(b, rate)
        assert down.shape == b.shape and abs(np.argmax(down[1]) - 90) <= 1
        w, x = recording(b, np.ones((2, 14)), rate)
        assert w.shape == (2, 4, 96) and x.shape == (2, 22)
        assert np.isfinite(w).all() and np.isfinite(x).all()
    assert np.std(degrade(b, 128)[0, 12:-12]) < 0.05
    with pytest.raises(ValueError):
        recording(b, np.ones((1, 14)), 360)


def test_alignment_is_class_conditional_and_skips_missing_domains():
    torch = pytest.importorskip("torch")
    from src.vf_multirate import alignment

    y = torch.tensor([0, 0, 1, 1] * 2)
    d = torch.tensor([0] * 4 + [1] * 4)
    z = torch.tensor([[0.0], [1.0], [2.0], [3.0]] * 2, requires_grad=True)
    assert alignment(z, y, d).item() == 0
    assert alignment(z, y, torch.zeros_like(d)).item() == 0
    loss = alignment(z + d[:, None], y, d)
    assert loss.item() == pytest.approx(1.0)
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_development_subjects_are_separate_for_every_fit():
    for name in ("full", "replicate", "plain", "single"):
        rows = json.loads((REPORT / f"vfr-{name}.json").read_text())["folds"]
        assert [r["fold"] for r in rows] == [0, 1, 2, 3, "mitdb", "incartdb", None]
        for r in rows:
            assert set(r["train"]).isdisjoint(r["test"])
            if isinstance(r["fold"], str):
                assert all(k.startswith(r["fold"] + "-") for k in r["test"])
                assert not any(k.startswith(r["fold"] + "-") for k in r["train"])
        assert len(set(k for r in rows[:4] for k in r["test"])) == sum(len(r["test"]) for r in rows[:4])


def test_selection_checks_all_resolutions_and_retains_unchanged_fallback():
    from scripts.vfr_freeze import select
    from scripts.vft_metrics import matrix

    labels = np.array([3, 3, 2, 2])
    truth = np.array([3, 2, 2, 3])
    vf = np.eye(5)[labels] * 0.6 + 0.08
    cm = matrix(truth, labels, np.zeros(4, int))

    def task(p):
        return labels, dict(full=p, replicate=p), cm

    # A confident correction at one rate would remove a true F at another.
    tasks = [task(np.array([0.5, 0.00001, 0.5, 0.5])), task(np.array([0.00001, 0.5, 0.5, 0.5]))]
    rule, _ = select(vf, truth, tasks)
    for _, scores, _ in tasks:
        np.testing.assert_array_equal(
            correct(labels, vf, scores["full"], scores["replicate"], rule), labels
        )


def test_all_replayed_matrices_and_protected_metrics():
    from scripts.vfr_report import summarize

    cfg = json.loads((REPORT / "vfr-frozen.json").read_text())
    report = json.loads((REPORT / "vfr-summary.json").read_text())
    assert set(report) == set(cfg["cohorts"])
    for db in report:
        assert summarize(db, cfg) == report[db]
        assert not any(report[db]["switches_by_truth"][0])
        for label in "NS":
            assert report[db]["reference"][label] == report[db]["primary"][label]
