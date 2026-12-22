import numpy as np
from src.explain import explain
from src.portable import hgb_predict_proba


def test_logit_sum(bundle):
    model = bundle["model"]
    for row in np.random.default_rng(42).normal(size=(10, 84)):
        z = [base + v.sum() for base, v in (explain(model, row, c) for c in range(3))]
        p = np.exp(z)
        assert np.max(abs(p / p.sum() - hgb_predict_proba(model, row)[:3])) < 1e-12
