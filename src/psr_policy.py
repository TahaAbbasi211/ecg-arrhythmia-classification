"""Selective S abstention and recovery without changing any peak times."""

import numpy as np


def timing(a, fields):
    left, right, prior, following, noise, interval = (a[k] for k in fields)
    # Allow a less regular next cycle only under stronger classifier evidence.
    confirmed = ((abs(following - 1) < 0.12) & (a["pv"] < 0.02)) | ((a["ms"] > 0.9) & (a["pv"] < 0.05))
    return (
        confirmed
        & (interval > 0.33)
        & (left > 0.36)
        & (left < 0.80)
        & (right > 0.97)
        & (right < 1.38)
        & (left + right < 2.08)
        & (abs(prior - 1) < 0.12)
        & (noise < 0.06)
    )


def policy(a):
    p, pred = a["p"], a["pred"]
    if pred.shape != p.shape or (np.diff(p) <= 0).any():
        raise ValueError("Invalid timeline")
    s = pred == 1
    measured = s & (a["rr"] > 0)
    # Require irregularity on the full timeline and around repeated S calls
    # after weak deflections are filtered out. Missing anchors are insufficient.
    local = float(np.median(a["mad"][measured])) if measured.any() else 0.0
    unstable = bool(measured.sum() >= 3 and a["scatter"] > 0.10 and local > 0.10 and not a["dense"])
    weak = bool(a["anchors"] >= 60 and a["valid"].any() and a["coherence"] < 0.60)
    suppress = s & unstable & weak
    rhythm = timing(a, ("left", "right", "prior", "following", "noise", "interval")) | timing(
        a, ("l", "r", "prev", "after", "mad", "rr")
    )
    candidate = (
        (pred == 4)
        & a["high"]
        & (not bool(a["dense"]))
        & (a["call"] == 1)
        & (a["corr"] > 0.98)
        & (abs(a["height"] - 1) < 0.25)
        & (abs(a["steep"] - 1) < 0.12)
        & (a["ms"] > 0.75)
        & (a["mv"] < 0.01)
        & rhythm
    )
    changed = (
        a["valid"]
        & (a["coherence"] > 0.60)
        & (a["pcorr"] > -0.10)
        & (a["pcorr"] < 0.45)
        & (a["amp"] > 0.35)
        & (a["amp"] < 6)
    )
    recover = candidate & changed
    abstained = np.where(suppress, 4, pred)
    grids = dict(
        previous=(p, pred),
        rhythm_only=(p, np.where(candidate, 1, np.where(s & unstable, 4, pred))),
        suppress=(p, abstained),
        adaptive=(p, np.where(recover, 1, abstained)),
    )
    return grids, dict(suppress=suppress, recover=recover, local=local, weak=weak, unstable=unstable)
