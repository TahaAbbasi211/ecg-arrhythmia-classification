"""Cross-fit peak verifiers on the existing disjoint DS1 and INCART folds."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from src.r_verify import evidence
from src.research import RUN

WIDTHS = {"timing": 14, "template": 24, "shape": 54}


def fit(z, y):
    # Every detected event is a training example, including matched F and Q.
    return HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=2,
        learning_rate=0.1,
        early_stopping=False,
        random_state=42,
    ).fit(z, y == 5)


def prepare(d):
    z = np.empty((len(d["y"]), WIDTHS["shape"]), dtype=np.float32)
    for rec in np.unique(d["rec"]):
        ids = d["rec"] == rec
        z[ids] = evidence(d["x"][ids], d["b"][ids])
    np.save(RUN / "r-input.npy", z)
    return z


def train():
    from scripts.p_train import development

    d = development()
    z = prepare(d)
    groups = d["subjects"][d["rec"]]
    for name, width in reversed(WIDTHS.items()):
        scores = np.full(len(z), np.nan)
        for i in range(4):
            test = d["fold"] == i
            if set(groups[test]) & set(groups[~test]):
                raise ValueError("Patient overlap")
            m = fit(z[~test, :width], d["y"][~test])
            scores[test] = m.predict_proba(z[test, :width])[:, 1]
            print(name, i, int(test.sum()), flush=True)
        if not np.isfinite(scores).all():
            raise ValueError("Incomplete OOF")
        np.save(RUN / f"r-{name}.npy", scores)


if __name__ == "__main__":
    with threadpool_limits(2):
        train()
