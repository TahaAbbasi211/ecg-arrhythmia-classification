import numpy as np
from src.features_v3 import FEATURE_NAMES, FEATURE_GROUPS
from src.explain import explain
from src.pipeline import load_model
from src.research import REPORT, save, RUN
from src.portable import hgb_predict_proba

if __name__ == "__main__":
    x = np.load(RUN / "dev.npz")["x"][::50]
    model = load_model()["model"]
    effects = []
    for row in x:
        base, v = zip(*(explain(model, row, c) for c in range(3)))
        logits = np.array(base) + np.sum(v, axis=1)
        p = np.exp(logits - logits.max())
        np.testing.assert_allclose(p / p.sum(), hgb_predict_proba(model, row)[:3], atol=1e-12, rtol=0)
        effects.append(v)
    m = np.abs(effects).mean(0)
    save(
        REPORT / "importance.json",
        dict(
            rows=len(x),
            by_class={
                c: dict(sorted(zip(FEATURE_NAMES, v), key=lambda p: -p[1])) for c, v in zip("NSV", m)
            },
            groups={k: m[:, s].sum(1) for k, s in FEATURE_GROUPS.items()},
        ),
    )
