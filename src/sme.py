"""Source-calibrated specialist probabilities and selective routing for residual V calls."""

import numpy as np
from scipy.special import expit, softmax
from scipy.optimize import minimize

NAMES = ("morphology", "rhythm", "fusion")
# x contains 12 rhythm features, 3 wave regions, joint votes, correlations and prevalences.
VIEWS = (list(range(12, 63)), [*range(12), *range(63, 73), 73, 74], list(range(81)))


def features(a):
    x, v = a["x"], a["v"]
    z = np.column_stack(
        [
            x,
            v,
            a["encoder"],
            a["support"],
            a["p0"],
            a["adaptive"],
            a["flat"],
            a["bayes"],
            a["sd"],
            a["spread"],
        ]
    )
    if x.shape != (len(z), 65) or v.shape != (len(z), 8) or not np.isfinite(z).all():
        raise ValueError("Invalid specialist inputs")
    return z.astype(np.float32)


def weights(u):
    _, idx, n = np.unique(u, return_counts=True, return_inverse=True)
    return np.minimum(1, 128 / n[idx])


def fit_experts(z, y, u):
    from sklearn.ensemble import GradientBoostingClassifier

    target = (y == 1).astype(int)
    models = []
    for j, view in enumerate(VIEWS):
        clf = GradientBoostingClassifier(
            n_estimators=60, learning_rate=0.075, max_depth=3, min_samples_leaf=20, random_state=51 + j
        )
        w = weights(u) * np.where(target, 2.0, 1.0)
        clf.fit(z[:, view], target, sample_weight=w)
        trees = []
        for estimator in clf.estimators_[:, 0]:
            t = estimator.tree_
            trees.append(
                np.column_stack(
                    [
                        t.children_left,
                        t.children_right,
                        np.asarray(view)[np.maximum(t.feature, 0)],
                        t.threshold,
                        t.value[:, 0, 0] * clf.learning_rate,
                    ]
                ).tolist()
            )
        initial = np.average(target, weights=w)
        models.append(dict(bias=float(np.log(initial / (1 - initial))), trees=trees))
        np.testing.assert_allclose(predict(z, models[-1]), clf.decision_function(z[:, view]), atol=1e-6)
    return models


def predict(z, model):
    score = np.full(len(z), model["bias"], float)
    for tree in model["trees"]:
        t = np.asarray(tree)
        node = np.zeros(len(z), int)
        for _ in range(3):
            left, right, col, threshold, _ = t[node].T
            branch = np.where(z[np.arange(len(z)), col.astype(int)] <= threshold, left, right)
            node = np.where(left < 0, node, branch).astype(int)
        score += t[node, 4]
    return score


def scale(logits, y, w, prior, penalty):
    # Positive temperatures preserve each expert's ordering.
    def objective(params):
        size = logits.shape[1]
        z = logits * params[:size] + params[size:]
        loss = np.sum(w[:, None] * (np.logaddexp(0, z) - y[:, None] * z))
        delta = w[:, None] * (expit(z) - y[:, None])
        grad = np.r_[(logits * delta).sum(0), delta.sum(0)]
        diff = params - prior
        return loss + 0.5 * np.sum(penalty * diff**2), grad + penalty * diff

    n = logits.shape[1]
    result = minimize(
        objective, prior, jac=True, bounds=[(0.15, 3)] * n + [(-6, 6)] * n, method="L-BFGS-B"
    )
    if not result.success:
        raise ValueError(result.message)
    return result.x


def calibrate(logits, y, u, db):
    if not np.isfinite(logits).all() or len(set(u)) < 3 or len(set(y == 1)) < 2:
        raise ValueError("Invalid calibration split")
    n = logits.shape[1]
    w = weights(u)
    t = (y == 1).astype(float)
    global_fit = scale(
        logits, t, w, np.r_[np.ones(n), np.zeros(n)], np.r_[np.full(n, 10.0), np.full(n, 2.0)]
    )
    output = {}
    for domain in ["*", *sorted(set(db))]:
        use = (db == domain) if domain != "*" else np.ones(len(y), bool)
        fit = (
            global_fit
            if domain == "*"
            else scale(logits[use], t[use], w[use], global_fit, np.r_[np.full(n, 24.0), np.full(n, 6.0)])
        )
        z = logits[use] * fit[:n] + fit[n:]
        loss = np.average(np.logaddexp(0, z) - t[use, None] * z, axis=0, weights=w[use])
        if domain != "*":
            ratio = w[use].sum() / (w[use].sum() + 128)
            loss = ratio * loss + (1 - ratio) * output["*"]["loss"]
        output[str(domain)] = dict(slope=fit[:n], offset=fit[n:], loss=loss)
    return output


def combine(logits, cal):
    p = expit(logits * cal["slope"] + cal["offset"])
    # Downweight a lone outlier. Weights also reflect calibration-set log loss.
    distance = np.abs(p - np.median(p, axis=1)[:, None])
    gate = softmax(-8 * np.asarray(cal["loss"]) - 3 * distance, axis=1)
    q = np.sum(gate * p, axis=1)
    sd = np.sqrt(np.sum(gate * (p - q[:, None]) ** 2, axis=1))
    return np.column_stack([p, q, sd])


def probabilities(z, db, model):
    if not len(z):
        return np.empty((0, 6))
    logits = np.column_stack([predict(z, m) for m in model["experts"]])
    calibration = model["calibration"]
    result = np.empty((len(db), 6))
    for domain in np.unique(db):
        use = db == domain
        result[use, :5] = combine(logits[use], calibration.get(domain, calibration["*"]))
    result[:, 5] = combine(logits, calibration["*"])[:, 3]
    if not np.isfinite(result).all():
        raise ValueError("Invalid probabilities")
    return result
