"""Selective N/S assignment and V suppression without timeline changes."""

import numpy as np
from src.npr import FIELDS, confidence

ROUTES = (
    "repeated_n",
    "regular_n",
    "prior_n",
    "isolated_n",
    "spaced_n",
    "early_s",
    "repeated_x",
    "artifact_x",
    "normal_x",
)
DEST = (0, 0, 0, 0, 0, 1, 4, 4, 4)


def evidence(x, z, boost="full"):
    if (
        x.ndim != 2
        or x.shape[1] != len(FIELDS)
        or not np.isfinite(x).all()
        or not np.isin(x[:, 0], [2, 4]).all()
        or boost not in ("full", "no_transfer", "no_atrial")
    ):
        raise ValueError("Invalid candidate evidence")
    center, spread = confidence(z)
    if len(center) != len(x):
        raise ValueError("Mismatched scores")
    f = dict(zip(FIELDS, x.T, strict=True))
    beat, n, s, v = center.T
    ub, un, us, uv = spread.T
    real = beat - ub
    nonv = -v - uv
    typical = n - un
    sinus = -s - us
    transfer = np.clip((f["third_n"] - 0.78) * 5, 0, 1) + np.clip(
        (f["other_n"] - f["other_v"] + 0.03) * 10, 0, 1
    )
    atrial = f["p_visible"] * np.clip((f["p_fit"] - 0.8) * 5, 0, 1) * np.clip(f["p_median"] + 0.5, 0, 1)
    bonus = (0 if boost == "no_transfer" else transfer) + (0 if boost == "no_atrial" else atrial)
    vent = f["kind"] == 2
    regular = (f["clean_pre"] > 0.84) & (f["clean_pre"] < 1.27) & (f["pre"] > 0.36)
    recurrent = (f["restored"] > 0.02) & (f["early"] > 0.72)
    normal = (
        (f["n_fit"] > 0.94)
        & (f["third_n"] > 0.76)
        & (f["focus"] > 0.83)
        & (typical > 1)
        & (real > 1)
        & (sinus > 1)
    )
    strong = normal & regular & (nonv > 1) & (f["n_third"] > 0.92)
    premature = (f["clean_pre"] < 0.82) & (f["clean_pre"] > 0.35) & (f["clean_post"] > 0.8)
    sv = (
        (~vent)
        & premature
        & (real > 1)
        & (nonv > 1)
        & (f["n_fit"] > 0.90)
        & (f["p_fit"] > 0.75)
        & (f["third_n"] > 0.78)
        & (s - us > 0)
    )
    quality = real + typical + 0.5 * sinus + 0.5 * nonv + bonus
    # Repeated wide complexes may have intervening weak detections. Check
    # timing against the stronger neighbors before relaxing suppression.
    periodic = (
        (f["restored"] > 0.02)
        & (f["clean_pre"] > 0.85)
        & (f["n_third"] > 0.95)
        & (nonv > 0.25)
        & (typical > 1)
        & (real > 1)
    )
    local = quality + 2 * f["surrounding_n"]
    scores = [
        (recurrent & regular & normal & (nonv > 0), quality - 5),
        (vent & strong, quality - 10),
        (~vent & strong & (f["old_v"] == 1), local - 11),
        (~vent & strong & (f["variation"] < 0.07), local - 11),
        (~vent & strong & (f["pre"] > 0.4) & (f["post"] > 0.4), local - 11),
        (sv, s - us + 0.35 * (real + nonv) + 0.3 * bonus - 3),
        (vent & (recurrent | periodic), nonv + 0.5 * typical + 0.7 * bonus),
        (vent & (real < 0), nonv - 0.6 * (beat + ub) + 0.2 * bonus - 2),
        (vent & regular & (typical > 0), nonv + 0.6 * typical + 0.5 * bonus - 2),
    ]
    return np.column_stack([np.where(mask, val, -np.inf) for mask, val in scores]), transfer, atrial


def decide(x, z, limits, boost="full"):
    if set(limits) != set(ROUTES):
        raise ValueError("Invalid decision routes")
    cut = np.asarray([limits[name] for name in ROUTES], float)
    if cut.shape != (len(ROUTES),) or not np.isfinite(cut).all() or (cut < 0).any():
        raise ValueError("Invalid decision thresholds")
    scores, transfer, atrial = evidence(x, z, boost)
    margin = scores - cut
    active = margin > 0
    before = x[:, 0].astype(int)
    # First passing route wins. Prefer a supported class over abstention.
    route = np.where(active.any(1), active.argmax(1), -1)
    after = np.where(route >= 0, np.asarray(DEST)[route], before)
    return dict(before=before, after=after, margin=margin, route=route, transfer=transfer, atrial=atrial)


def apply(grid, peaks, info):
    p, q = grid
    pos = np.searchsorted(p, peaks)
    prev, after = info["before"], info["after"]
    if (
        p.ndim != 1
        or p.shape != q.shape
        or peaks.ndim != 1
        or (np.diff(p) <= 0).any()
        or (np.diff(peaks) <= 0).any()
        or (pos >= len(p)).any()
        or not np.array_equal(p[pos], peaks)
        or not np.array_equal(q[pos], prev)
        or after.shape != peaks.shape
        or not np.isin(prev, [2, 4]).all()
        or not ((prev == after) | np.isin(after, [0, 1, 4])).all()
    ):
        raise ValueError("Incompatible verification grid")
    out = q.copy()
    out[pos] = after
    return p.copy(), out
