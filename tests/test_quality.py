import numpy as np
from src.quality import assess


def test_quality():
    assert assess(np.ones(900), 360)["category"] == "unusable"
    assert assess([float("inf")] * 100, 360)["category"] == "unusable"
    x = np.sin(np.arange(7200) / 9)
    assert assess(x, 360)["category"] == "excellent"
    x[:720] = 0
    assert assess(x, 360)["windows"] == [[0, 720, ["flat"]]]
    x[700:900] = np.nan
    assert assess(x, 360)["category"] == "unusable"
    assert assess(np.random.default_rng(42).normal(size=7200), 360)["category"] == "poor"
