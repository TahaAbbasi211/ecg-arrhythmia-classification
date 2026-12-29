"""Patient-balanced diagonal metric and worst-patient robust optimization."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, softmax
from src.mst_policy import patient_weights
from src.encoder_features import COLUMNS
from src.encoder_rank import revise

MODES = ("full", "balanced", "beat")
TAU = 0.12


def objective(losses, mode, tau=TAU):
    """Entropy-regularized worst group risk and derivative with respect to group losses."""
    n = len(losses)
    if mode == "full":
        return tau * (logsumexp(losses / tau) - np.log(n)), softmax(losses / tau)
    return losses.mean(), np.full(n, 1 / n)


def metric(x, y, u, mode):
    if (
        mode not in MODES
        or x.ndim != 2
        or len(x) != len(y)
        or y.shape != u.shape
        or y.ndim != 1
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid metric input")
    people, ids, count = np.unique(u, return_counts=True, return_inverse=True)
    if len(people) < 3:
        raise ValueError("Need several donors")
    w = patient_weights(u) if mode != "beat" else np.full(len(x), 1 / len(x))
    center = w @ x
    scale = np.sqrt(np.maximum(w @ np.square(x - center), 0.025**2))
    z = np.clip((x - center) / scale, -4, 4)
    label = np.where(y > 2, 0, y)
    donors = []
    distance = []
    for c in range(3):
        take = label == c
        mass = np.bincount(ids[take], minlength=len(people))
        if (mass > 0).sum() < 2:
            raise ValueError("Insufficient independent class donors")
        sums = np.zeros((len(people), z.shape[1]))
        np.add.at(sums, ids[take], z[take])
        if mode != "beat":
            sums /= np.maximum(1, mass[:, None])
            mass = (mass > 0).astype(float)
        # Exclude every beat of the anchor patient when forming training prototypes.
        reference = (sums.sum(0) - sums) / (mass.sum() - mass[:, None])
        distance.append(np.square(z - reference[ids]))
        donors.append(sums.sum(0) / mass.sum())
    # S is compared to the pooled other and ventricular classes separately.
    sign = np.where(label == 1, 1.0, -1.0)
    data = np.stack([distance[c] - distance[1] for c in (0, 2)], axis=1) * sign[:, None, None]
    use = np.column_stack((label != 2, label != 0)).astype(float)
    use /= use.sum(1, keepdims=True)
    data = data.reshape(-1, z.shape[1])

    def value(b, stats=False):
        score = (data @ b).reshape(-1, 2)
        err = (np.logaddexp(0, -score) * use).sum(1)
        risks = np.bincount(ids, weights=err) / count
        risk, group = objective(risks, mode)
        if mode == "beat":
            risk = err.mean()
            group = count / len(ids)
        if stats:
            return dict(
                risk=risk,
                mean=risks.mean(),
                worst=risks.max(),
                weights=dict(zip(people.tolist(), group, strict=True)),
            )
        grad = -(expit(-score) * use) * (group / count)[ids, None]
        return risk + 0.15 * (b @ b), data.T @ grad.ravel() + 0.30 * b

    fit = minimize(
        value,
        np.full(z.shape[1], 1 / z.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, 1)] * z.shape[1],
        options={"maxiter": 250},
    )
    if not fit.success:
        raise ValueError(f"Metric learning failed: {fit.message}")
    return dict(
        center=center,
        scale=scale,
        prototypes=np.stack(donors),
        weights=fit.x,
        training=value(fit.x, True),
    )


def margins(x, model):
    if x.ndim != 2 or x.shape[1] != len(model["center"]) or not np.isfinite(x).all():
        raise ValueError("Invalid feature grid")
    z = np.clip((x - model["center"]) / model["scale"], -4, 4)
    dist = np.square(z[:, None] - np.asarray(model["prototypes"])) @ model["weights"]
    return np.clip(dist[:, [0, 2]] - dist[:, 1:2], -6, 6)


def design(q, margin, vote):
    if (
        margin.shape != (len(q), 2)
        or vote.shape != (len(q), 4)
        or not np.isfinite(q).all()
        or ((q < 0) | (q > 1)).any()
    ):
        raise ValueError("Invalid confidence inputs")
    return np.column_stack(
        (logit(np.clip(q, 0.001, 0.999)), margin, np.median(vote[:, :3], axis=1), np.ones(len(q)))
    )


def calibrate(a, y, u):
    w = patient_weights(u)
    if len(np.unique(u)) < 2 or len(np.unique(y == 1)) < 2:
        raise ValueError("Need independent patients and both outcomes")
    prior = np.array([0.8, 0.10, 0.10, 0.25, -0.25])
    target = (y == 1).astype(float)

    def loss(b):
        z = a @ b
        delta = b - prior
        return (
            w @ (np.logaddexp(0, z) - target * z) + 0.025 * delta @ delta,
            a.T @ (w * (expit(z) - target)) + 0.05 * delta,
        )

    fit = minimize(
        loss, prior, jac=True, method="L-BFGS-B", bounds=[(0.15, 3)] + [(0, 2)] * 3 + [(-4, 4)]
    )
    if not fit.success:
        raise ValueError("Calibration did not converge")
    return fit.x


def lopo(a, y, u):
    """Every out-of-fold score uses calibration coefficients fitted without its patient."""
    q = np.empty(len(y))
    models = {}
    for person in np.unique(u):
        test = u == person
        b = calibrate(a[~test], y[~test], u[~test])
        models[str(person)] = b
        q[test] = expit(a[test] @ b)
    return models, q


def scores(a, u, models):
    q = np.empty(len(a))
    for person in np.unique(u):
        use = u == person
        if person in models:
            q[use] = expit(a[use] @ models[person])
        else:
            q[use] = expit(a[use] @ np.asarray(list(models.values())).T).mean(1)
    return q


def routes(x, v, h):
    f = dict(zip(COLUMNS, x.T))
    regular = (f["v_rate"] < 0.15) & (f["width"] < 1.3) & (f["s_timing"] < 0.12)
    high = (v[:, :3].min(1) > 0.55) & (v[:, 3] >= 10) & (f["n_early"] < 0.03) & (f["n_pause"] > 0.9)
    isolated = (
        (f["v_rate"] < 0.02)
        & (f["s_ssl_nearest"] < 0.35)
        & (f["v_ssl_nearest"] > 0.5)
        & (f["n_early"] < 0.03)
    )
    confident = (
        (f["s_ssl_nearest"] < 0.18)
        & (f["s_ssl_nearest"] < f["v_ssl_nearest"])
        & (f["cluster_v"] < 0.5)
        & (np.median(v[:, :3], axis=1) > 0.3)
    )
    return np.select([regular & high, regular & isolated, regular & confident], [1, 2, 3], 0)


def limits(q, r, y):
    return [1.0] + [
        max(floor, float(q[(r == j) & (y != 1)].max(initial=0)) + 0.02)
        for j, floor in enumerate((0.5, 0.55, 0.65), 1)
    ]


def infer(a, person, model):
    h = margins(a["x"], model["metric"])
    design_matrix = design(a["prob"], h, a["vote"])
    q = scores(design_matrix, np.repeat(person, len(h)), model["folds"])
    r = routes(a["x"], a["vote"], h)
    return q, r, h


def apply(a, q, r, limit):
    if (
        r.shape != q.shape
        or len(q) != len(a["idx"])
        or not np.isfinite(q).all()
        or ((q < 0) | (q > 1)).any()
    ):
        raise ValueError("Invalid decisions")
    selected = (r > 0) & (q > np.asarray(limit)[r])
    return revise(a["prior"], a["keep"], a["idx"], selected), np.where(selected, r, 0)
