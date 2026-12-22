import numpy as np
from src.batch import predict
from src.portable import hgb_predict_proba


def test_batch(bundle):
    x = np.random.default_rng(42).normal(size=(256, 84))
    m = bundle["model"]
    ref = np.array([hgb_predict_proba(m, row) for row in x])
    assert abs(predict(m, x) - ref).max() < 1e-12
