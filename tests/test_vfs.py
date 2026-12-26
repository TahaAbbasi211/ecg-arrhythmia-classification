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
