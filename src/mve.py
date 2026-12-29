"""Two-lead view learners and disagreement-aware S probabilities for research."""

import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from src.mst_policy import patient_weights
from src.encoder_rank import revise

# Each branch includes local coupling and context. Waveform blocks are disjoint.
VIEWS = {
    "pre": [*range(12), *range(12, 25), 60],
    "qrs": [*range(12), *range(25, 38), 61],
    "post": [*range(12), *range(38, 51), 62],
    "joint": [*range(12), *range(51, 65)],
    "all": list(range(65)),
}


def fit_branch(x, y, u, columns, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier

    w = np.sqrt(patient_weights(u))
    estimator = HistGradientBoostingClassifier(
        learning_rate=0.105,
        max_iter=55,
        max_leaf_nodes=9,
        l2_regularization=1.5,
        min_samples_leaf=18,
        early_stopping=False,
        random_state=seed,
    )
    estimator.fit(x[:, columns], y == 1, sample_weight=w / w.mean())
    trees = []
    for (tree,) in estimator._predictors:
        n = tree.nodes
        trees.append(
            np.column_stack(
                [n[k] for k in ("feature_idx", "num_threshold", "left", "right", "value", "is_leaf")]
            )
        )
    # Pad the leaf slots to allow simultaneous traversal of all boosting rounds.
    depth = max(t.get_max_depth() for (t,) in estimator._predictors)
    shape = max(map(len, trees))
    data = np.stack([np.pad(t, ((0, shape - len(t)), (0, 0))) for t in trees])
    model = dict(columns=columns, bias=estimator._baseline_prediction.item(), depth=depth, nodes=data)
    np.testing.assert_allclose(predict(x, model), estimator.decision_function(x[:, columns]), atol=1e-10)
    return model


def predict(x, model):
    if x.ndim != 2 or x.shape[1] != 65 or not np.isfinite(x).all():
        raise ValueError("Invalid morphology views")
    nodes = np.asarray(model["nodes"])
    a = x[:, model["columns"]]
    result = np.empty(len(a))
    tree = np.arange(len(nodes))
    for lo in range(0, len(a), 1024):
        b = a[lo : lo + 1024]
        row = np.arange(len(b))[:, None]
        index = np.zeros((len(b), len(nodes)), int)
        for _ in range(model["depth"]):
            n = nodes[tree, index]
            left = b[row, n[:, :, 0].astype(int)] <= n[:, :, 1]
            child = np.where(left, n[:, :, 2], n[:, :, 3])
            index = np.where(n[:, :, 5], index, child).astype(int)
        result[lo : lo + len(b)] = nodes[tree, index, 4].sum(1) + model["bias"]
    return result


def logits(x, models):
    return np.column_stack([predict(x, models[name]) for name in VIEWS])


def design(z, p):
    if (
        z.shape != (len(p), len(VIEWS))
        or not np.isfinite(z).all()
        or p.ndim != 1
        or not np.isfinite(p).all()
        or ((p != -1) & ((p < 0) | (p > 1))).any()
    ):
        raise ValueError("Invalid ensemble")
    # Reduce the influence of a branch far from the median log odds.
    z = np.clip(z, -8, 8)
    agreement = 1 / (1 + np.square(z - np.median(z, axis=1, keepdims=True)))
    pooled = (agreement * z).sum(1) / agreement.sum(1)
    spread = expit(z).std(1)
    prior = np.where(p >= 0, logit(np.clip(p, 0.001, 0.999)), 0.0)
    return np.column_stack((pooled, z[:, -1], prior, spread, np.ones(len(p)))), spread


def calibrate(a, y, u, base, strength):
    if len(set(u)) < 3 or len(set(y == 1)) < 2:
        raise ValueError("Insufficient calibration patients")
    w = patient_weights(u)
    truth = (y == 1).astype(float)

    def loss(b):
        z = a @ b
        delta = b - base
        return (
            w @ (np.logaddexp(0, z) - truth * z) + strength * (delta @ delta) / 2,
            a.T @ (w * (expit(z) - truth)) + strength * delta,
        )

    fit = minimize(loss, base, jac=True, method="L-BFGS-B", bounds=[(0, 2)] * 3 + [(-4, 0), (-4, 4)])
    if not fit.success:
        raise ValueError("Failed calibration")
    return fit.x


def strata(u, p):
    return 2 * np.char.startswith(u.astype(str), "svdb-").astype(int) + (p < 0).astype(int)


def probabilities(z, p, u, models):
    a, sd = design(z, p)
    cells = strata(u, p)
    q = np.empty(len(p))
    for cell in np.unique(cells):
        use = cells == cell
        q[use] = expit(a[use] @ models[str(cell)])
    return q, sd, cells


def confidence(q, sd):
    return q - 1.25 * sd


def thresholds(q, sd, cells, y):
    # No automatic changes for a stratum lacking negative examples.
    result = []
    for cell in range(4):
        negative = (cells == cell) & (y != 1)
        high = confidence(q, sd)[negative].max(initial=0.70) if negative.any() else 1.0
        result.append(min(1.0, high + 0.01))
    return np.asarray(result)


def decide(a, q, sd, cells, limits):
    if (
        any(v.shape != a["idx"].shape for v in (q, sd, cells))
        or not np.isfinite(q + sd).all()
        or ((q < 0) | (q > 1) | (sd < 0) | (cells < 0) | (cells > 3)).any()
        or np.shape(limits) != (4,)
        or not np.isfinite(limits).all()
    ):
        raise ValueError("Invalid evidence")
    mask = confidence(q, sd) > np.asarray(limits)[cells]
    return revise(a["prior"], a["keep"], a["idx"], mask), mask


def infer(a, person, model):
    z = logits(a["x"], model["branches"])
    return probabilities(z, a["prob"], np.repeat(person, len(z)), model["calibration"])
