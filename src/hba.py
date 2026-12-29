"""Hierarchical logistic ECG calibration with patient-level predictive uncertainty."""

import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from numpy.polynomial.hermite import hermgauss
from src.encoder_rank import revise

# A Gaussian random intercept for each source and each participant.
DOMAIN_SD = 0.5
PATIENT_SD = 0.85
PENALTY = np.array([0.25, 0.4, 0.18, 0.18, 0.18, 0.2, 0.3, 0.2, 0.18, 0.18])
NODES, WEIGHTS = hermgauss(17)


def features(a):
    p = a["mixed"]
    x, v = a["x"], a["v"]
    if (
        x.shape != (len(p), 65)
        or v.shape != (len(p), 8)
        or not all(np.isfinite(t).all() for t in (p, x, v))
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("Invalid patient grid")

    def odds(b):
        return logit(np.clip(b, 0.002, 0.998))

    bilateral = np.minimum(v[:, 1], v[:, 4])
    level = np.log((x[:, 63] + 0.005) / (x[:, 64] + 0.005))
    # Center all contextual predictors near zero. No test labels or patient codes enter.
    grid = np.column_stack(
        (
            odds(p),
            np.ones(len(p)),
            odds(a["encoder"]) / 3,
            odds(a["support"]) / 3,
            odds(bilateral) / 3,
            level / 2,
            x[:, 0] - 0.7,
            x[:, 1] - 1,
            (x[:, 58] + x[:, 36]) - 1,
            (odds(a["adaptive"]) - odds(a["p0"])) / 2,
        )
    )
    if not np.isfinite(grid).all():
        raise ValueError("Non-finite features")
    return grid


def train(x, y, people, hierarchical=True):
    if (
        x.shape != (len(y), len(PENALTY))
        or people.shape != y.shape
        or not np.isfinite(x).all()
        or len(set(people)) < 3
        or len(set(y == 1)) < 2
    ):
        raise ValueError("Invalid calibration data")
    patients, ids, counts = np.unique(people, return_inverse=True, return_counts=True)
    names = np.array([name.partition("-")[0] for name in people])
    domains, db = np.unique(names, return_inverse=True)
    matrix = x
    scales = PENALTY
    if hierarchical:
        matrix = np.column_stack((x, np.eye(len(domains))[db], np.eye(len(patients))[ids]))
        scales = np.r_[PENALTY, np.repeat(DOMAIN_SD, len(domains)), np.repeat(PATIENT_SD, len(patients))]
    # A power likelihood caps each patient's contribution at 64 equivalent beats.
    w = np.minimum(1.0, 64 / counts[ids])
    target = (y == 1).astype(float)
    prior = np.zeros(matrix.shape[1])
    prior[0] = 1.0
    precision = 1 / scales**2

    def objective(b):
        t = matrix @ b
        delta = b - prior
        return (
            w @ (np.logaddexp(0, t) - target * t) + 0.5 * delta @ (precision * delta),
            matrix.T @ (w * (expit(t) - target)) + precision * delta,
        )

    opt = minimize(
        objective, prior, jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-12}
    )
    if not opt.success:
        raise ValueError(opt.message)
    p = expit(matrix @ opt.x)
    hessian = matrix.T @ ((w * p * (1 - p))[:, None] * matrix) + np.diag(precision)
    # Marginal posterior for global and domain coefficients. Never reuse patient intercepts.
    n = len(PENALTY) + (len(domains) if hierarchical else 0)
    return dict(
        mean=opt.x[:n],
        covariance=np.linalg.inv(hessian)[:n, :n],
        hierarchical=hierarchical,
        domains=domains.tolist() if hierarchical else [],
        patients=len(patients),
        candidates=len(y),
    )


def posterior(x, domain, model):
    if x.ndim != 2 or x.shape[1] != len(PENALTY) or not np.isfinite(x).all():
        raise ValueError("Invalid prediction data")
    domains = model["domains"]
    design = x
    extra = 0.0
    if model["hierarchical"]:
        indicators = np.zeros((len(x), len(domains)))
        extra = PATIENT_SD**2
        if domain in domains:
            indicators[:, domains.index(domain)] = 1.0
        else:
            extra += DOMAIN_SD**2
        design = np.column_stack((x, indicators))
    mean = design @ model["mean"]
    variance = np.sum((design @ model["covariance"]) * design, axis=1) + extra
    sd = np.sqrt(np.maximum(0.0, variance))
    draws = expit(mean[:, None] + np.sqrt(2.0) * sd[:, None] * NODES)
    q = draws @ WEIGHTS / np.sqrt(np.pi)
    spread = np.sqrt(np.maximum(0, (draws**2) @ WEIGHTS / np.sqrt(np.pi) - q**2))
    return q, spread, expit(mean - 1.645 * sd)


def evidence(a, fit, domain):
    x = features(a)
    q, sd, lower = posterior(x, domain, fit["hierarchical"])
    flat = posterior(x, domain, fit["flat"])[0]
    p = a["mixed"]
    # Partial pooling of the update toward the earlier score when evidence is weak.
    weight = 0.5 / (1 + (sd / 0.12) ** 2)
    mixed = p + weight * (q - p)
    v = a["v"]
    disagreement = np.abs(v[:, 1] - v[:, 4])
    uncertainty = sd + 0.25 * disagreement + 0.25 * a["spread"]
    score = 0.55 * lower + 0.25 * mixed + 0.20 * a["support"] - 0.20 * uncertainty
    return dict(
        flat=flat, bayes=q, sd=sd, lower=lower, mixed=mixed, uncertainty=uncertainty, score=score
    )


def decisions(a, stats, limit):
    if not np.isfinite(limit) or not 0 <= limit <= 1:
        raise ValueError("Invalid cutoff")
    if any(v.shape != a["idx"].shape or not np.isfinite(v).all() for v in stats.values()):
        raise ValueError("Invalid evidence")
    mask = (stats["score"] > limit) & (stats["lower"] > 0.5)
    return revise(a["prior"], a["keep"], a["idx"], mask), mask
