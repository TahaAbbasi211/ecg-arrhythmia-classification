import numpy as np
import pytest


def test_temporal_context():
    torch = pytest.importorskip("torch")
    from src.deep_learning import BeatNet, sequences

    g = np.array([1, 1, 2, 2, 2])
    ids = sequences(g, 1)
    assert (g[ids.numpy()] == g[:, None]).all()
    for family in ["cnn", "temporal", "hybrid"]:
        assert BeatNet(family)(torch.zeros(5, 3, 200), torch.ones(5, 2)).shape == (5, 3)
