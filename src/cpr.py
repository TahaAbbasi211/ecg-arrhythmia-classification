"""Cross-patient ECG retrieval, class prototypes and adaptive score calibration."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.spatial.distance import cdist
from src.encoder_features import COLUMNS, DIM
from src.mst_policy import patient_weights
from src.encoder_rank import revise

CONTEXT = (
    "coupling",
    "pause",
    "rr_seconds",
    "width",
    "normal_error",
    "previous_error",
    "s_local",
    "v_local",
    "cluster_v",
    "s_timing",
    "s_qrs",
    "n_early",
    "s_rate",
    "v_rate",
    "width_rank",
    "s_pre",
    "n_pause",
    "s_nearest_proto",
    "s_ssl_nearest",
    "s_ssl_top3",
    "v_ssl_nearest",
    "n_ssl_nearest",
    "s_ssl_qrs",
    "v_ssl_qrs",
    "n_ssl_qrs",
    "s_ssl_best_pre",
)
MODES = ("full", "retrieval", "prototype", "global")


def representation(x, bank):
    if x.ndim != 2 or x.shape[1] != len(COLUMNS) + DIM or not np.isfinite(x).all():
        raise ValueError("Invalid ECG features")
    h = x[:, [COLUMNS.index(k) for k in CONTEXT]]
    h = np.clip((h - bank["center"]) / bank["scale"], -3, 3)
    return np.column_stack((h, x[:, len(COLUMNS) :] * 1.3))


def exemplars(z, count=12):
    # Deterministic farthest-first traversal, seeded by the class medoid proxy.
    d = np.square(z - z.mean(0)).sum(1)
    i = int(d.argmin())
    ids = [i]
    best = np.square(z - z[i]).sum(1)
    while len(ids) < count and best.max() > 1e-10:
        i = int(best.argmax())
        ids.append(i)
        best = np.minimum(best, np.square(z - z[i]).sum(1))
    return z[ids]


def make_bank(x, y, u):
    if len(x) != len(y) or y.shape != u.shape or y.ndim != 1:
        raise ValueError("Invalid bank labels")
    h = x[:, [COLUMNS.index(k) for k in CONTEXT]]
    w = patient_weights(u)
    center = w @ h
    scale = np.sqrt(np.maximum(w @ np.square(h - center), 0.025**2))
    bank = dict(center=center, scale=scale, classes=[])
    z = representation(x, bank)
    for c in range(3):
        take = np.where(y > 2, 0, y) == c
        people = np.unique(u[take])
        if len(people) < 4:
            raise ValueError("Insufficient independent donors")
        rows = [z[take & (u == p)] for p in people]
        examples = [exemplars(row) for row in rows]
        bank["classes"].append(
            dict(
                people=people.tolist(),
                means=np.stack([r.mean(0) for r in rows]),
                keys=np.concatenate(examples),
                starts=np.cumsum([0] + [len(r) for r in examples[:-1]]),
            )
        )
    return bank


def distances(z, people, bank):
    # One minimum per donor. Repeated beats from one person cannot fill the top three.
    result = []
    for group in bank["classes"]:
        exclude = people[:, None] == np.asarray(group["people"])
        near = np.minimum.reduceat(cdist(z, group["keys"]), group["starts"], axis=1)
        means = cdist(z, group["means"])
        for d in (near, means):
            d[exclude] = np.inf
            if (np.isfinite(d).sum(1) < 3).any():
                raise ValueError("Insufficient external matches")
        result.append([np.partition(d, 2, axis=1)[:, :3].mean(1) for d in (near, means)])
    return np.asarray(result).transpose(2, 1, 0)


def evidence(x, prob, people, bank):
    if (
        people.shape != prob.shape
        or prob.shape != (len(x),)
        or not np.isfinite(prob).all()
        or ((prob < 0) | (prob > 1)).any()
    ):
        raise ValueError("Invalid patient grid")
    z = representation(x, bank)
    if not len(x):
        return np.empty((0, 5))
    d = np.concatenate(
        [distances(z[i : i + 256], people[i : i + 256], bank) for i in range(0, len(z), 256)]
    )
    # Positive margins favor S over each of other and V.
    margin = np.log((d[:, :, [0, 2]] + 0.1) / (d[:, :, 1:2] + 0.1))
    return np.column_stack((margin.reshape(len(z), 4), logit(np.clip(prob, 0.001, 0.999))))


def design(h, mode):
    if mode not in MODES:
        raise ValueError("Unknown retrieval mode")
    a = h.copy()
    if mode == "prototype":
        a[:, :2] = 0
    if mode == "retrieval":
        a[:, 2:4] = 0
    a[:, :4] *= 10
    return np.column_stack((a, np.ones(len(h))))


def logistic(a, y, u, base=None):
    target = (y == 1).astype(float)
    if len(np.unique(target)) < 2 or len(np.unique(u)) < 2:
        raise ValueError("Both outcomes and multiple people required")
    w = patient_weights(u)
    initial = np.zeros(a.shape[1]) if base is None else base
    strength = 0.01 if base is None else 1 / len(np.unique(u))

    def objective(b):
        z = a @ b
        delta = b - initial
        return (
            w @ (np.logaddexp(0, z) - target * z) + 0.5 * strength * (delta @ delta),
            a.T @ (w * (expit(z) - target)) + strength * delta,
        )

    fit = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=[(0, 8)] * 5 + [(-15, 15)])
    if not fit.success:
        raise ValueError("Failed calibration")
    return fit.x


def calibrate(h, y, u, mode):
    a = design(h, mode)
    base = logistic(a, y, u)
    domains = np.array([v.split("-")[0] for v in u])
    models = {"global": base}
    for domain in np.unique(domains):
        ids = domains == domain
        if mode != "global" and len(np.unique(u[ids])) >= 4 and len(np.unique(y[ids] == 1)) == 2:
            models[str(domain)] = logistic(a[ids], y[ids], u[ids], base)
    centers = {}
    for domain in np.unique(domains):
        ids = domains == domain
        if domain in models:
            centers[str(domain)] = patient_weights(u[ids]) @ h[ids]
    return dict(models=models, centers=centers, scale=np.maximum(h.std(0), 0.01))


def probability(h, mode, config, domain):
    models = config["models"]
    b = np.asarray(models.get(domain, models["global"]))
    if domain not in models and len(h) and config["centers"]:
        # Unseen source. Blend toward source calibrators using the window's
        # unlabeled distance margins and incoming transformer confidence.
        names = list(config["centers"])
        gap = (np.array([config["centers"][k] for k in names]) - h.mean(0)) / config["scale"]
        weights = np.exp(-np.square(gap).mean(1))
        b = (b + weights @ np.array([models[k] for k in names])) / (1 + weights.sum())
    return expit(design(h, mode) @ b)


def decisions(x, h, q):
    if (
        q.shape != (len(x),)
        or h.shape != (len(x), 5)
        or not np.isfinite(q).all()
        or not np.isfinite(h).all()
    ):
        raise ValueError("Invalid prototype scores")
    f = dict(zip(COLUMNS, x.T))
    both = (h[:, 1] > 0) & (h[:, 3] > 0)
    distinctive = (
        (f["n_ssl_nearest"] > 0.8)
        & (f["s_ssl_nearest"] < 0.2)
        & (f["s_ssl_top3"] > 0.25)
        & (f["v_rate"] < 0.15)
        & (f["width"] < 1.2)
        & (f["n_early"] < 0.02)
        & (f["cluster_v"] < 0.85)
        & (f["s_timing"] < 0.12)
        & (q > 0.1)
        & (h[:, 1] > -0.15)
        & (h[:, 3] > -0.15)
    )
    timing = (
        (f["v_rate"] < 0.15)
        & (f["cluster_v"] < 0.1)
        & (f["s_timing"] < 0.08)
        & (f["width"] < 1.2)
        & (f["n_ssl_nearest"] > 0.30)
        & (q > 0.75)
        & both
    )
    separated = (q > 0.8) & both & (f["v_ssl_nearest"] > 0.4) & (f["cluster_v"] < 0.1)
    return np.select([distinctive, timing, separated], [1, 2, 3], 0)


def classify(prior, keep, idx, x, h, domain, cfg, mode="full"):
    q = probability(h, mode, cfg["heads"][mode], domain)
    routes = decisions(x, h, q)
    return revise(prior, keep, idx, routes > 0), q, routes
