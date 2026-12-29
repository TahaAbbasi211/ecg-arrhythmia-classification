"""Six-way calibration and model-based risks for keeping V versus changing to S."""

import numpy as np
from scipy.special import softmax, logit, logsumexp
from scipy.optimize import minimize
from src.sme import weights

LABELS = ("N", "S", "V", "F", "Q", "unmatched")
# Research costs. S mistakes on other classes incur an extra penalty.
KEEP = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
CHANGE = np.array([2.0, 0.0, 4.0, 3.0, 2.0, 2.0])


def design(a, use_bank):
    x, v = a["x"], a["v"]
    if x.shape != (len(v), 65) or v.shape != (len(x), 8) or a["bank"].shape != (len(x), 12):
        raise ValueError("Invalid views")
    previous = np.column_stack(
        [
            a[k]
            for k in (
                "mixture",
                "morphology",
                "rhythm",
                "fusion",
                "mixed",
                "flat",
                "bayes",
                "encoder",
                "support",
            )
        ]
    )
    if ((previous < 0) | (previous > 1)).any():
        raise ValueError("Invalid expert probability")
    signals = [
        logit(np.clip(previous, 0.002, 0.998)) / 3,
        a["sd"],
        a["spread"],
        v[:, :6],
        np.log1p(v[:, 6:]) / 5,
        x[:, :12],
        x[:, 25:38],
        x[:, 51:],
        x[:, [22, 23, 24, 48, 49, 50]],
    ]
    if use_bank:
        bank = a["bank"]
        signals.extend([bank[:, :11], bank[:, 0] - a["mixture"], bank[:, 0] * bank[:, 2]])
    z = np.column_stack(signals)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite features")
    return z


def solve(fn, prior, bounds=None):
    opt = minimize(
        fn, prior, jac=True, bounds=bounds, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-10}
    )
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x


def objective(logits, t, w):
    loss = w @ (logsumexp(logits, axis=1) - (t * logits).sum(1))
    return loss, (softmax(logits, axis=1) - t) * w[:, None]


def fit(z, y, u):
    if (
        z.ndim != 2
        or len(z) != len(y)
        or y.shape != u.shape
        or not np.isfinite(z).all()
        or set(y) != set(range(6))
        or len(set(u)) < 3
    ):
        raise ValueError("Invalid classifier split")
    w = weights(u)
    t = np.eye(6)[y]
    mean = np.average(z, axis=0, weights=w)
    sd = np.maximum(0.10, np.sqrt(np.average((z - mean) ** 2, axis=0, weights=w)))
    x = np.column_stack([np.ones(len(z)), np.clip((z - mean) / sd, -5, 5)])
    penalty = np.full((x.shape[1], 1), 12.0)
    penalty[0] = 0.1

    def loss(b):
        beta = b.reshape(-1, 6)
        value, grad = objective(x @ beta, t, w)
        return value + 0.5 * np.sum(penalty * beta**2), (x.T @ grad + penalty * beta).ravel()

    beta = solve(loss, np.zeros(x.shape[1] * 6)).reshape(-1, 6)
    return dict(mean=mean, scale=sd, beta=beta)


def logits(z, model):
    scaled = np.clip((z - model["mean"]) / model["scale"], -5, 5)
    return np.column_stack([np.ones(len(z)), scaled]) @ model["beta"]


def calibrate(raw, y, u):
    if (
        raw.shape != (len(y), 6)
        or y.shape != u.shape
        or not np.isfinite(raw).all()
        or not set(y) <= set(range(6))
        or len(set(u)) < 3
    ):
        raise ValueError("Invalid calibration split")
    w = weights(u)
    t = np.eye(6)[y]
    prior = np.r_[np.ones(6), np.zeros(6)]
    penalty = np.r_[np.full(6, 16.0), np.full(6, 4.0)]

    def loss(b):
        val, grad = objective(raw * b[:6] + b[6:], t, w)
        diff = b - prior
        return val + 0.5 * penalty @ (diff**2), np.r_[(grad * raw).sum(0), grad.sum(0)] + penalty * diff

    b = solve(loss, prior, [(0.15, 3)] * 6 + [(-4, 4)] * 6)
    return dict(slope=b[:6], offset=b[6:])


def posterior(z, model):
    raw = logits(z, model)
    cal = softmax(raw * model["slope"] + model["offset"], axis=1)
    return cal, softmax(raw, axis=1)


def risks(p):
    if (
        p.ndim != 2
        or p.shape[1] != 6
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1)
    ):
        raise ValueError("Invalid posterior")
    return p @ KEEP, p @ CHANGE


def limits(benefit, y, u, people):
    if (
        not set(u) <= set(people)
        or not np.isfinite(benefit).all()
        or y.shape != benefit.shape
        or y.shape != u.shape
    ):
        raise ValueError("Invalid risk split")
    maxima = {k: float(benefit[(u == k) & (y != 1)].max(initial=0)) for k in people}
    return dict(maxima=maxima, limit=max(0.5, max(maxima.values())))
