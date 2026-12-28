"""Morphology retrieval and query-specific prototypes for residual S scoring."""

import numpy as np
from scipy.special import expit, logit
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from src.cpr import CONTEXT, evidence, probability, representation
from src.cpr_guard import guarded
from src.encoder_features import COLUMNS
from src.mst_policy import patient_weights
from src.encoder_rank import revise

MODES = ("full", "static", "morphology")
ALPHA = 0.05


def parent(prior, keep, idx, x, p, person, cfg):
    domain = person.split("-")[0]
    h = evidence(x, p, np.repeat(person, len(idx)), cfg["bank"])
    q = probability(h, "full", cfg["heads"]["full"], domain)
    result, route = guarded(prior, keep, idx, x, h, q)
    retr = probability(h, "retrieval", cfg["heads"]["retrieval"], domain)
    take = route == 0
    return result, idx[take], x[take], p[take], q[take], retr[take], h[take]


def morphology(z):
    # The encoder stores wide and pre-QRS views for each of two leads.
    weights = np.array(
        [
            1.0
            if key
            in (
                "width",
                "normal_error",
                "s_qrs",
                "s_pre",
                "s_timing",
                "coupling",
                "pause",
                "s_ssl_qrs",
                "v_ssl_qrs",
                "n_ssl_qrs",
            )
            else 0.45
            for key in CONTEXT
        ]
    )
    emb = z[:, len(CONTEXT) :].reshape(len(z), 2, 2, 32)
    return np.column_stack(
        (
            z[:, : len(CONTEXT)] * weights,
            (emb * np.array([1.8, 1.15])[None, None, :, None]).reshape(len(z), 128),
        )
    )


def refine(z, keys, means, starts):
    """Shrink the donor mean toward the most similar exemplar for each query."""
    d = cdist(z, keys)
    base = cdist(z, means)
    nearest = np.minimum.reduceat(d, starts, axis=1)
    # Choose the closest key within each donor and compute the exact
    # distance to its convex blend with that donor's class prototype.
    ends = np.r_[starts[1:], len(keys)]
    ids = np.column_stack([i + d[:, i:j].argmin(1) for i, j in zip(starts, ends, strict=True)])
    delta = np.square(keys - np.repeat(means, ends - starts, axis=0)).sum(1)[ids]
    weight = 0.25 + 0.5 * expit(3 * (base - nearest))
    sq = (1 - weight) * base**2 + weight * nearest**2 - weight * (1 - weight) * delta
    return np.stack((nearest, base, np.sqrt(np.maximum(0, sq))), axis=-1)


def retrieve(x, person, bank):
    z = morphology(representation(x, bank))
    if not len(x):
        return np.empty((0, 3, 2))
    groups = []
    for group in bank["classes"]:
        donors = np.array(group["people"])
        keys = morphology(np.asarray(group["keys"]))
        means = morphology(np.asarray(group["means"]))
        if (donors != person).sum() < 3:
            raise ValueError("Insufficient independent donors")
        d = refine(z, keys, means, np.asarray(group["starts"]))
        d[:, donors == person] = np.inf
        groups.append(np.partition(d, 2, axis=1)[:, :3].mean(1))
    dist = np.stack(groups, axis=-1)
    return np.log((dist[:, :, [0, 2]] + 0.1) / (dist[:, :, 1:2] + 0.1))


def design(p, retr, m, mode):
    if (
        mode not in MODES
        or m.shape != (len(p), 3, 2)
        or p.shape != retr.shape
        or not np.isfinite(m).all()
    ):
        raise ValueError("Invalid prototype scores")
    base = np.column_stack((p, retr))
    if not np.isfinite(base).all() or ((base < 0) | (base > 1)).any():
        raise ValueError("Invalid incoming scores")
    # Keep the older high-variance joint logit out of the recalibration.
    a = logit(np.clip(base, 0.001, 0.999))
    proto = m[:, 1 if mode == "static" else 2]
    if mode == "morphology":
        proto = np.zeros_like(proto)
    return np.column_stack((a, 5 * m[:, 0], 5 * proto, np.ones(len(p))))


def fit(a, y, people):
    weights = patient_weights(people)
    if len(set(people)) < 2 or len(set(y == 1)) != 2:
        raise ValueError("Insufficient calibration data")
    prior = np.array([0.4, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0])

    def objective(b):
        z = a @ b
        delta = b - prior
        return weights @ (np.logaddexp(0, z) - (y == 1) * z) + 0.05 * delta @ delta, a.T @ (
            weights * (expit(z) - (y == 1))
        ) + 0.1 * delta

    result = minimize(objective, prior, jac=True, method="L-BFGS-B", bounds=[(0, 2)] * 6 + [(-3, 3)])
    if not result.success:
        raise ValueError("Recalibration failed")
    return result.x


def gate(x, h, m, q):
    f = dict(zip(COLUMNS, x.T))
    # Recurrent narrow shapes can have a near-identical V neighbor.
    repeated = (
        (f["cluster_v"] >= 0.5)
        & (f["cluster_v"] < 0.85)
        & (f["n_early"] < 0.02)
        & (f["n_pause"] > 0.95)
        & (f["n_ssl_nearest"] > 0.5)
        & (f["s_ssl_nearest"] < 0.15)
        & (f["s_timing"] < 0.08)
        & (f["v_rate"] < 0.15)
        & (f["s_local"] > 0.01)
        & (f["width"] >= 0.8)
        & (f["width"] < 1.2)
        & (h[:, :4].min(1) > 0.05)
    )
    match = (
        (f["s_ssl_nearest"] < 0.25)
        & (f["s_ssl_nearest"] < f["v_ssl_nearest"])
        & (f["s_timing"] < 0.12)
        & (f["v_rate"] < 0.15)
        & (f["cluster_v"] < 0.1)
        & (f["width"] < 1.3)
        & (f["n_ssl_nearest"] > 0.3)
        & (f["s_local"] > 0.01)
        & (f["s_ssl_nearest"] < 0.5 * f["n_ssl_nearest"])
    )
    support = (m[:, 0, 1] > 0) & (m[:, 2, 1] > 0)
    return np.select([repeated & support & (q > 0.30), match & support & (q > 0.5)], [1, 2], 0)


def conformal(maxima, alpha=ALPHA):
    """Patient-level upper order statistic for any false change in a group."""
    values = np.asarray(maxima, dtype=float)
    if (
        values.ndim != 1
        or not 0 < alpha < 1
        or not np.isfinite(values).all()
        or ((values < 0) | (values > 1)).any()
    ):
        raise ValueError("Invalid patient risk inputs")
    rank = int(np.ceil((len(values) + 1) * (1 - alpha)))
    return 1.0 if rank > len(values) else float(np.sort(values)[rank - 1])


def decide(prior, keep, idx, x, h, m, q, limit):
    if (
        q.shape != idx.shape
        or not np.isfinite(q).all()
        or ((q < 0) | (q > 1)).any()
        or not 0 <= limit <= 1
    ):
        raise ValueError("Invalid risk threshold")
    route = gate(x, h, m, q)
    accepted = np.where(q > limit, route, 0)
    return revise(prior, keep, idx, accepted > 0), accepted
