"""Preserve refined recovery calls and add prototype-backed decisions."""

import numpy as np
from src.mvr import FIELDS
from src.mvr_consistency import refine
from src.mvr_policy import limit, merge
from src.mvr_scores import scores
from src.pim import encode, distances


def proposals(x, previous, prob, fixed):
    z = dict(zip(FIELDS, x.T, strict=True))
    eligible = (
        ~(fixed[0] | fixed[1])
        & (z["anchors"] >= 12)
        & (z["stable_previous"] < 0.14)
        & (z["stable_following"] < 0.14)
        & (z["scatter"] < 0.10)
    )
    s = (
        eligible
        & (z["call_s"] == 1)
        & (z["pre"] < 0.80)
        & (z["post"] > 1.10)
        & (z["post"] < 1.60)
        & (z["scatter"] < 0.07)
        & (z["local_shape"] > 0.94)
        & (z["normal_shape"] > 0.94)
        & (z["amplitude_ratio"] < 1.26)
        & (z["ventricular_shape"] < 0.9)
        & (previous["S"] > 0.72)
        & (previous["V"] < 0.04)
        & (prob["S"] > 0.55)
        & (prob["V"] < 0.025)
    )
    v = (
        eligible
        & (z["call_v"] == 1)
        & (z["pre"] < 0.76)
        & (z["post"] > 1.17)
        & (np.abs(z["sum"] - 2) < 0.10)
        & (z["normal_shape"] < 0.70)
        & (z["relative_width"] > 1.2)
        & (z["relative_slope"] < 0.80)
        & (z["contrast"] > 2.5)
        & ((z["normal_shape"] < 0.25) | (z["early_energy"] < 0.15) | (z["amplitude_ratio"] > 1.2))
        & (previous["V"] > 0.60)
        & (previous["S"] < 0.05)
        & (prob["V"] > 0.45)
    )
    return s & ~v, v & ~s


def verify(code, bank, proposed):
    s, v = proposed
    take = s | v
    out = [np.zeros(len(s), bool), np.zeros(len(s), bool)]
    if take.any():
        d = distances(code[take], bank)
        out[0][take] = s[take] & (d["S"] < 0.235) & (d["S"] < 0.75 * np.minimum(d["N"], d["V"]))
        out[1][take] = v[take] & (d["V"] < 0.50) & (d["V"] < 0.72 * np.minimum(d["N"], d["S"]))
    return tuple(out)


def extend(fixed, extra, prob):
    """Apply additional budgets without displacing any earlier call."""
    return tuple(
        old | limit(new, prob[c], max(0, min(cap, total - int(old.sum()))))
        for old, new, c, cap, total in zip(fixed, extra, "SV", (4, 8), (24, 96), strict=True)
    )


def evaluate(a, cfg):
    x = a["x"]
    if len(x) != len(a["q"]):
        raise ValueError("Invalid timeline size")
    previous = scores(x, cfg["previous"])
    fixed = refine(x, previous)
    code, prob = encode(x, cfg["model"])
    proposed = proposals(x, previous, prob, fixed)
    verified = verify(code, cfg["bank"], proposed)
    masks = dict(
        refined=fixed,
        without_bank=extend(fixed, proposed, prob),
        uncapped=tuple(old | new for old, new in zip(fixed, verified, strict=True)),
        adaptive=extend(fixed, verified, prob),
    )
    return {name: merge(a, *pair) for name, pair in masks.items()}, prob
