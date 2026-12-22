import numpy as np
from scripts.evaluate import compare, protocols
from src.metrics import metrics, bootstrap
from src.grouped import folds


def test_identity():
    assert len(protocols()) == 21 and "202" not in protocols() and "232" in protocols()
    g = np.repeat(np.arange(12), 4)
    for a, b in folds(np.tile(np.arange(4), 12), g, 4):
        assert not set(g[a]) & set(g[b])


def test_miss_extra_and_excluded():
    r = compare(
        np.array([100, 300, 600]),
        np.array([0, 1, 4]),
        dict(peaks=np.array([101, 450, 602]), pred=np.array([0, 2, 2]), scores=np.ones((3, 4))),
    )
    assert r["matched"].sum() == 1
    assert r["full"][1, 4] == r["full"][4, 2] == 1
    assert metrics(r["full"])["accuracy"] == 1 / 3
    assert metrics(r["matched"])["classes"]["S"]["recall"] is None
    assert bootstrap([r["matched"]], 100, 42)["s_f1"]["valid"] == 0
