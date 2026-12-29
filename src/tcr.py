"""Temporal contrastive inference, recording-specific calibration and selective S recovery."""

import numpy as np
from scipy.special import expit, logit, softmax
from scipy.optimize import minimize
from src.encoder_rank import revise
from src.mst_policy import patient_weights
from src.tcr_context import sequence, DIM

MODES = ("global", "temporal", "adaptive")
ALPHA = 0.025


def embed(seq, model):
    def linear(x, key):
        return x @ model[key]["matrix"] + model[key]["bias"]

    if seq.ndim != 2 or seq.shape[1] != DIM or not np.isfinite(seq).all():
        raise ValueError("Invalid temporal context")
    x = np.clip((seq - model["center"]) / model["scale"], -5, 5)
    z = linear(np.tanh(linear(x, "first")), "second")
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-10)
    return z, softmax(linear(z, "head"), axis=1)


def neighbours(z, codes, loc):
    # Reference prototypes come only from the recording's frozen predictions.
    support = np.zeros((len(loc), 3))
    for j in range(0, len(loc), 64):
        ii = loc[j : j + 64]
        cosine = z[ii] @ z.T
        cosine[np.arange(len(ii)), ii] = -np.inf
        kernel = np.exp((np.minimum(1, cosine) - 1) / 0.035)
        support[j : j + len(ii)] = kernel @ (codes[:, None] == np.arange(3))
    return support / (1 + support.sum(1, keepdims=True))


def context(a, encoder):
    idx = a["idx"]
    if not len(idx):
        return np.empty((0, 6))
    p, keep, prior = a["p"], a["keep"], a["prior"]
    revise(prior, keep, idx, np.zeros(len(idx), bool))
    loc = np.searchsorted(np.flatnonzero(keep), idx)
    seq = sequence(p, keep, prior)
    np.testing.assert_array_equal(seq[loc], a["seq"])
    z, t = embed(seq, encoder)
    return np.column_stack((t[loc], neighbours(z, prior[keep], loc)))


def odds(p):
    return logit(np.clip(p, 0.001, 0.999))


def design(a, h):
    p = a["prob"]
    if (
        h.shape != (len(p), 6)
        or not np.isfinite(h).all()
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("Invalid calibration inputs")
    v = a["votes"]
    x = a["x"]
    # Estimate a local offset and slope from patient rhythm, with shrinkage for sparse records.
    local = (v[:, 1] + v[:, 4]) / 2
    rate = np.clip(np.log((x[:, 63] + 0.01) / (x[:, 64] + 0.01)), -3, 3)
    level = odds(np.array([(p.sum() + 0.5) / (len(p) + 10)]))[0] + 3
    interaction = np.clip(level, -2, 2) * np.clip(odds(p), -4, 4) / 4
    return np.column_stack(
        (
            odds(p),
            np.ones(len(p)),
            odds(h[:, 1]),
            odds(h[:, 4]),
            odds(local),
            rate,
            np.full(len(p), level),
            interaction,
        )
    )


def fit(a, y, u, mode):
    size = {"global": 2, "temporal": 3, "adaptive": 8}[mode]
    x = a[:, :size]
    if len(set(u)) < 3 or len(set(y == 1)) != 2 or not np.isfinite(x).all():
        raise ValueError("Insufficient calibration data")
    w = patient_weights(u)
    initial = np.array([0.88, 0, 0.12, 0.08, 0.08, 0, 0, 0])[:size]

    def objective(b):
        z = x @ b
        delta = b - initial
        return (
            w @ (np.logaddexp(0, z) - (y == 1) * z) + 0.025 * delta @ delta,
            x.T @ (w * (expit(z) - (y == 1))) + 0.05 * delta,
        )

    bounds = [(0.25, 2), (-2, 2)] + [(0, 1)] * 3 + [(-0.5, 0.5)] * 3
    model = minimize(objective, initial, jac=True, bounds=bounds[:size], method="L-BFGS-B")
    if not model.success:
        raise ValueError("Failed calibration")
    return np.pad(model.x, (0, 8 - size))


def selective(a, h, q):
    # The centre must have evidence from both sides or independent waveform neighbours.
    votes = a["votes"]
    x = a["x"]
    past, future = votes[:, 1], votes[:, 4]
    both = np.minimum(past, future)
    rhythm = (both > 0.45) & (votes[:, 6] >= 8) & (h[:, 4] > 0.45) & (h[:, 1] > 0.55)
    shape = (x[:, 36] > 0.55) & (x[:, 58] > 0.65) & (h[:, 1] > 0.4) & (h[:, 4] > 0.35)
    strength = np.maximum(both, np.minimum(x[:, 36], x[:, 58]))
    score = 0.55 * q + 0.20 * h[:, 4] + 0.15 * h[:, 1] + 0.10 * strength - 0.12 * np.abs(past - future)
    return np.where(rhythm | shape, score, 0.0)


def cutoff(people, u, y, s, alpha=ALPHA):
    if (
        len(set(people)) != len(people)
        or not set(u) <= set(people)
        or s.shape != y.shape
        or s.shape != u.shape
        or not np.isfinite(s).all()
        or not 0 < alpha < 1
    ):
        raise ValueError("Invalid risk split")
    maxima = {name: float(s[(u == name) & (y != 1)].max(initial=0)) for name in people}
    rank = int(np.ceil((len(people) + 1) * (1 - alpha)))
    limit = sorted(maxima.values())[rank - 1] if rank <= len(people) else 1.0
    return dict(limit=max(0.60, limit), alpha=alpha, maxima=maxima, rank=rank)


def infer(a, h, model):
    grid = design(a, h)
    scores = {name: expit(grid @ model["weights"][name]) for name in MODES}
    s = selective(a, h, scores["adaptive"])
    flag = s > model["risk"]["limit"]
    updated = revise(a["prior"], a["keep"], a["idx"], flag)
    return updated, flag, s, scores
