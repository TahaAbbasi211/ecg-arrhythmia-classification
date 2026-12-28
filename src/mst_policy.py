"""Cross-patient confidence calibration and automatic S/V research decisions."""

import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from src.encoder_features import COLUMNS
from src.encoder_rank import revise


def margins(logits):
    z = np.asarray(logits, dtype=float)
    if z.ndim != 3 or not len(z) or z.shape[2] != 3 or not np.isfinite(z).all():
        raise ValueError("Invalid transformer outputs")
    odds = z[:, :, 1] - np.logaddexp(z[:, :, 0], z[:, :, 2])
    return odds.mean(0), odds.std(0)


def patient_weights(u):
    _, index, count = np.unique(u, return_inverse=True, return_counts=True)
    weight = 1.0 / count[index]
    return weight / weight.sum()


def calibrate(logits, y, u):
    mu, spread = margins(logits)
    if y.shape != mu.shape or u.shape != y.shape or len(np.unique(u)) < 2 or len(np.unique(y == 1)) != 2:
        raise ValueError("Need distinct calibration patients and both outcomes")
    w = patient_weights(u)
    score = mu - spread

    def objective(params):
        z = params[0] * score + params[1]
        return w @ (np.logaddexp(0.0, z) - z * (y == 1))

    fit = minimize(objective, [1.0, 0.0], method="L-BFGS-B", bounds=[(0.0, 10.0), (-15.0, 15.0)])
    if not fit.success:
        raise ValueError("Calibration did not converge")
    p = expit(fit.x[0] * score + fit.x[1])
    limit = max(0.70, np.ceil(100 * p[y != 1].max()) / 100)
    return dict(
        slope=fit.x[0],
        intercept=fit.x[1],
        limit=limit,
        prevalence=w @ (y == 1),
        nll_raw=objective([1.0, 0.0]),
        nll=fit.fun,
    )


def decide(prior, keep, idx, x, logits, cfg, raw=False):
    mu, spread = margins(logits)
    if (
        mu.shape != idx.shape
        or x.ndim != 2
        or len(x) != len(idx)
        or x.shape[1] < len(COLUMNS)
        or not np.isfinite(x).all()
        or not np.isfinite(list(cfg.values())).all()
    ):
        raise ValueError("Invalid calibration or signal grid")
    f = dict(zip(COLUMNS, x[:, : len(COLUMNS)].T, strict=True))
    score = mu - spread
    p = expit(score if raw else cfg["slope"] * score + cfg["intercept"])
    # The distinctive-match route comes from the earlier exploratory SSL audit.
    nearest = f["s_ssl_nearest"]
    closer = nearest < f["v_ssl_nearest"]
    distinct = (
        (nearest < 0.10)
        & closer
        & (f["n_ssl_nearest"] > 0.8)
        & (f["s_ssl_top3"] > 0.25)
        & (f["width"] < 1.2)
        & (f["n_early"] < 0.02)
        & (f["cluster_v"] < 0.85)
        & (f["v_rate"] < 0.15)
        & (p > cfg["prevalence"])
    )
    rhythm = (
        (nearest < 0.2)
        & closer
        & (f["n_ssl_nearest"] > 0.5)
        & (f["width"] < 1.3)
        & (f["s_timing"] < 0.04)
        & (f["cluster_v"] < 0.10)
        & (f["v_rate"] < 0.15)
        & (p > 0.5)
    )
    high = p > cfg["limit"]
    route = np.select([distinct, rhythm, high], [1, 2, 3], 0)
    return revise(prior, keep, idx, route > 0), p, spread, route
