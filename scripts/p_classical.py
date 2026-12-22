"""RR-only and P-region HGB controls on exactly the CNN folds."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from src.p_region import RR_WIDTH
from src.research import RUN


def estimator():
    return HistGradientBoostingClassifier(
        class_weight="balanced",
        max_iter=100,
        max_leaf_nodes=12,
        learning_rate=0.08,
        min_samples_leaf=40,
        early_stopping=False,
        random_state=42,
        l2_regularization=2,
    )


def evaluate():
    with np.load(RUN / "p-development.npz") as data:
        y, fold = data["y"], data["fold"]
    with np.load(RUN / "p-context.npz") as archive:
        z = archive["f"]
    for name, x in (("rr_tree", z[:, :RR_WIDTH]), ("p_tree", z)):
        pred = np.zeros(len(y))
        for i in range(4):
            test = fold == i
            tr = (~test) & (y < 2)
            model = estimator()
            model.fit(x[tr], y[tr])
            pred[test] = model.predict_proba(x[test])[:, 1]
            print(name, i, flush=True)
        np.save(RUN / f"p-{name}.npy", pred[None, :])


if __name__ == "__main__":
    with threadpool_limits(2):
        evaluate()
