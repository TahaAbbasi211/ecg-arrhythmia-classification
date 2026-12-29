"""Cross-patient discriminant metric, rhythm votes and domain-specific risk limits."""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit, logit
from src.encoder_features import COLUMNS, DIM
from src.encoder_rank import revise
from src.mar import conformal
from src.mst_policy import patient_weights

ALPHA = 0.05
MODES = ("full", "no_vote", "no_metric", "ordinary")


def learn(x, y, u, penalty=3.0):
    """Fisher metric with a penalty on within-class patient-mean dispersion."""
    if x.ndim != 2 or len(x) != len(y) or y.shape != u.shape or y.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Invalid training rows")
    w = patient_weights(u)
    center = w @ x
    scale = np.sqrt(np.maximum(w @ np.square(x - center), 0.025**2))
    z = np.clip((x - center) / scale, -4, 4)
    means = []
    scatter = np.eye(x.shape[1]) * 0.35
    for c in range(3):
        use = np.where(y > 2, 0, y) == c
        people = np.unique(u[use])
        if len(people) < 3:
            raise ValueError("Insufficient independent patients per class")
        a = z[use]
        group = u[use]
        weights = patient_weights(group)
        mean = weights @ a
        means.append(mean)
        residual = a - mean
        patient = np.stack([residual[group == key].mean(0) for key in people])
        scatter += (
            residual.T @ (residual * weights[:, None]) + penalty * patient.T @ patient / len(patient)
        ) / 3
    means = np.stack(means)
    diff = means - means.mean(0)
    _, basis = eigh(diff.T @ diff, scatter, subset_by_index=[x.shape[1] - 2, x.shape[1] - 1])
    return dict(center=center, scale=scale, basis=basis, centers=means @ basis)


def project(x, model):
    if x.ndim != 2 or x.shape[1] != len(model["center"]) or not np.isfinite(x).all():
        raise ValueError("Invalid metric inputs")
    z = np.clip((x - model["center"]) / model["scale"], -4, 4) @ model["basis"]
    d = np.square(z[:, None] - np.asarray(model["centers"])).sum(-1)
    return np.clip(0.5 * (d[:, [0, 2]] - d[:, 1:2]), -5, 5)


def votes(p, prior, keep, idx):
    """Vote using other retained beats with matching normalized RR pairs."""
    revise(prior, keep, idx, np.zeros(len(idx), bool))
    if p.shape != prior.shape or not np.isfinite(p).all() or (np.diff(p) <= 0).any():
        raise ValueError("Invalid time grid")
    result = np.zeros((len(idx), 4))
    pos = np.flatnonzero(keep)
    if len(pos) < 3 or not len(idx):
        return result
    t = p[pos]
    b = prior[pos]
    med = np.median(np.diff(t))
    rr = np.diff(t, prepend=t[0] - med, append=t[-1] + med) / med
    pair = np.column_stack((rr[:-1], rr[1:]))
    for j, i in enumerate(np.searchsorted(pos, idx)):
        lo, hi = np.searchsorted(t, [t[i] - 300 * 360, t[i] + 300 * 360 + 1])
        ids = np.arange(lo, hi)
        ids = ids[(ids != i) & (b[ids] < 3)]
        gap = (t[ids] - t[i]) / 360
        delta = np.abs(pair[ids] - pair[i]).sum(1)
        w = np.exp(-delta / 0.10 - np.abs(gap) / 180)
        for k, choose in enumerate([gap < 0, gap > 0, np.abs(gap) <= 45]):
            counts = np.bincount(b[ids[choose]], weights=w[choose], minlength=3)
            result[j, k] = counts[1] / (1 + counts.sum())
        result[j, 3] = np.sum((b[ids] == 1) & (delta < 0.12))
    return result


def features(previous, margin, v, mode):
    if mode not in MODES or margin.shape != (len(previous), 2) or v.shape != (len(previous), 4):
        raise ValueError("Invalid score inputs")
    if mode == "no_vote":
        v = np.zeros_like(v)
    if mode == "no_metric":
        margin = np.zeros_like(margin)
    return np.column_stack(
        (
            logit(np.clip(previous, 0.001, 0.999)),
            margin,
            v[:, :3].mean(1),
            np.log1p(v[:, 3]),
            np.ones(len(v)),
        )
    )


def recalibrate(a, y, u, base=None):
    if base is None:
        base = np.array([0.85, 0.08, 0.08, 0.25, 0.08, -0.15])
    base = np.asarray(base)
    if len(np.unique(u)) < 3 or len(np.unique(y == 1)) < 2:
        return base.copy()
    w = patient_weights(u)
    strength = 1.0 / len(np.unique(u))

    def loss(b):
        z = a @ b
        delta = b - base
        return (
            w @ (np.logaddexp(0, z) - (y == 1) * z) + 0.5 * strength * delta @ delta,
            a.T @ (w * (expit(z) - (y == 1))) + strength * delta,
        )

    fit = minimize(
        loss, base, jac=True, method="L-BFGS-B", bounds=[(0.15, 3)] + [(0, 2)] * 4 + [(-4, 4)]
    )
    if not fit.success:
        raise ValueError("Score calibration failed")
    return fit.x


def eligible(x, m, v, margin, q, mode):
    if x.shape != (len(q), len(COLUMNS) + DIM) or m.shape != (len(q), 3, 2) or not np.isfinite(q).all():
        raise ValueError("Invalid residual features")
    f = dict(zip(COLUMNS, x.T))
    agreement = (v[:, :3] > 0.18).sum(1) >= 2
    metric = (margin[:, 1] > 0) & (margin[:, 0] > -0.5)
    if mode == "no_vote":
        agreement = np.ones(len(x), bool)
    if mode == "no_metric":
        metric = np.ones(len(x), bool)
    timing = (f["n_early"] < 0.02) & (f["s_timing"] < 0.12) & (f["n_pause"] > 0.8)
    recurrent = (
        timing
        & (f["cluster_v"] >= 0.5)
        & (f["cluster_v"] < 0.85)
        & (f["n_ssl_nearest"] > 0.5)
        & (f["s_ssl_nearest"] < 0.18)
        & (f["v_rate"] < 0.15)
        & (f["width"] < 1.2)
        & (f["n_pause"] > 0.95)
        & (m[:, 0, 1] > 0.08)
        & (m[:, 2, 1] > 0.1)
        & (q > 0.45)
    )
    clean = (
        timing
        & (f["s_ssl_nearest"] < 0.20)
        & (f["s_ssl_nearest"] < f["v_ssl_nearest"])
        & (f["v_rate"] < 0.15)
        & (f["width"] < 1.25)
        & (f["s_local"] > 0.02)
        & (f["cluster_v"] < 0.45)
        & (q > 0.60)
    )
    return np.select([recurrent & agreement & metric, clean & agreement & metric], [1, 2], 0)


def cutoff(people, u, y, q, r):
    if len(set(people)) != len(people) or not set(u) <= set(people):
        raise ValueError("Invalid risk partition")
    maxima = {key: float(q[(u == key) & (y != 1) & (r > 0)].max(initial=0)) for key in people}
    return dict(maxima=maxima, limit=conformal(list(maxima.values()), ALPHA))


def apply(prior, keep, idx, q, r, limit):
    if (
        q.shape != idx.shape
        or r.shape != q.shape
        or not np.isfinite(q).all()
        or ((q < 0) | (q > 1)).any()
        or not 0 <= limit <= 1
    ):
        raise ValueError("Invalid risk scores")
    route = np.where(q > limit, r, 0)
    return revise(prior, keep, idx, route > 0), route
