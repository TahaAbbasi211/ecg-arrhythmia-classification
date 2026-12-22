"""Research-only temperature scaling and selective risk."""

import numpy as np
from src.metrics import ratio


def temperature(p, t):
    if not np.isfinite(t) or t <= 0:
        raise ValueError("Temperature must be finite and positive")
    z = np.log(np.maximum(p, 1e-15)) / t
    values = np.exp(z - z.max(1, keepdims=True))
    return values / values.sum(1, keepdims=True)


def reliability(y, p):
    def bins(flag, values):
        ids = np.minimum((values * 10).astype(int), 9)
        rows = [
            [int((ids == j).sum()), float(values[ids == j].mean()), float(flag[ids == j].mean())]
            for j in np.unique(ids)
        ]
        return dict(bins=rows, ece=sum(n * abs(a - b) for n, a, b in rows) / len(y))

    return dict(
        brier=float(((np.eye(3)[y] - p) ** 2).sum(1).mean()),
        log_loss=float(-np.log(p[np.arange(len(y)), y].clip(1e-15)).mean()),
        top=bins(y == p.argmax(1), p.max(1)),
        classes={k: bins(y == i, p[:, i]) for i, k in enumerate("NSV")},
    )


def selective(y, p, threshold):
    ordered = np.sort(p, axis=1)
    accept = ordered[:, -1] - ordered[:, -2] >= threshold
    return dict(
        coverage=accept.mean(),
        rejection=1 - accept.mean(),
        risk=ratio((p[accept].argmax(1) != y[accept]).sum(), accept.sum()),
        rejected={k: ratio(((y == i) & ~accept).sum(), (y == i).sum()) for i, k in enumerate("NSV")},
    )
