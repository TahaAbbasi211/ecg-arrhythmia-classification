"""Selective recovery using local rhythm and votes from independent patients."""

import numpy as np
from src.lqr import NAMES
from src.avd_guard import apply
from src.avd import logits, FIELDS

ROUTES = (
    "weak_gap",
    "wide_gap",
    "new_gap",
    "recurrent",
    "isolated",
    "early",
    "review",
    "normal",
    "coupled_gap",
    "stable_gap",
    "unanchored_gap",
)


def evidence(x):
    if (
        x.ndim != 2
        or x.shape[1] != len(NAMES)
        or not np.isfinite(x).all()
        or not np.isin(x[:, 0], [0, 4, 5, 6]).all()
    ):
        raise ValueError("Invalid retrieval grid")
    f = dict(zip(NAMES, x.T, strict=True))
    t, z, g, w = f["type"], f["logit"], f["gain"], f["width"]
    early, late, cycle = f["early"], f["late"], f["cycle"]
    focus = f["focus"]
    v, n = f["local_v"], f["local_n"]
    support = f["v_support"]
    lock = np.clip(1 - f["v_pre"] / 0.1, 0, 1)
    rhythm = np.clip(1 - abs(cycle - 2) / 0.3, 0, 1)
    joint = np.minimum(v, f["v_fit"])
    gap = (
        (t == 5)
        & (early < 0.83)
        & (late > 1.10)
        & (cycle > 1.65)
        & (focus > 0.77)
        & (g > 0.10)
        & (w >= 60)
        & (v > n + 0.18)
    )
    known = gap & (f["extra"] == 0) & (z > 0) & (v > 0.68)
    weak = known & (g < 0.8)
    coupled = (
        weak
        & (early < 0.7)
        & (focus > 0.8)
        & (f["variation"] < 0.08)
        & (abs(cycle - 2) < 0.18)
        & (f["v_pre"] < 0.09)
        & (n < 0.4)
    )
    regular = (
        (t == 5)
        & (z > 2)
        & (early < 0.78)
        & (focus > 0.91)
        & (f["variation"] < 0.04)
        & (abs(cycle - 2) < 0.09)
        & (g > 0.33)
        & (g < 0.8)
        & (w >= 60)
        & (v > n + 0.1)
        & ~coupled
    )
    unanchored = (
        (t == 5)
        & (z > 1)
        & (early < 0.8)
        & (focus > 0.8)
        & (f["variation"] < 0.09)
        & (abs(cycle - 2) < 0.20)
        & (g < 0.8)
        & (w >= 60)
        & ~known
        & ~regular
    )
    novel = gap & (f["extra"] == 1) & (v > 0.90) & (support >= 2) & (lock > 0.15)
    stable = (focus > 0.92) & (joint > 0.92) & (z > 1.5) & (v > n) & (support >= 1)
    strong = (t == 4) & stable & (g > 1.18)
    recurrent = strong & (support >= 10) & (f["density"] < 0.12)
    early_x = strong & ~recurrent & (early < 0.92) & (lock > 0.15)
    masks = [
        weak & ~coupled & ~regular,
        known & ~weak,
        novel,
        recurrent,
        strong & ~recurrent & ~early_x,
        early_x,
        (t == 6) & stable & (f["n_fit"] < 0.91),
        (t == 0) & stable & (g > 1.35) & (f["n_fit"] < 0.96) & (lock > 0.2),
        coupled,
        regular,
        unanchored,
    ]
    route = np.full(len(x), -1, int)
    for i, mask in enumerate(masks):
        route[mask] = i
    cross = np.clip((f["third_v"] - f["third_negative"]) * 8, -1, 1) + np.clip(
        (f["ventricular"] - f["negative"]) * 5, -0.5, 0.5
    )
    cross += np.clip((f["third_v"] - 0.85) * 4, -0.8, 0.4)
    shape = np.clip((v - n) * 3, 0, 1) + np.clip((v - 0.9) * 10, -1, 1)
    reliable = np.clip((focus - 0.95) * 10, -1, 0.5) + np.clip((joint - 0.96) * 10, -0.5, 0.4)
    gap_score = z + rhythm + lock + shape + np.clip((focus - 0.9) * 5, -1, 0.5)
    beat_score = z + reliable + 0.5 * lock + 0.5 * shape + np.clip((g - 1) * 0.5, 0, 0.7)
    return route, np.where(t == 5, gap_score, beat_score), cross


def model_score(x, tree):
    # Use the same portable numeric split evaluator as AVD. Only the leading
    # columns are used by these smaller trees.
    return logits(np.pad(x, ((0, 0), (0, len(FIELDS) - x.shape[1]))), tree)


def decide(x, config):
    if "local" in config:
        # Either separately calibrated rule can trigger recovery.
        local = decide(x, config["local"])
        transfer = decide(x, config["transfer"])
        use_local = local["active"] & ~transfer["active"]
        return {key: np.where(use_local, local[key], transfer[key]) for key in local}
    if tuple(config["routes"]) != ROUTES:
        raise ValueError("Route mismatch")
    weight, limit = (np.asarray(config[n], float) for n in ("weights", "limits"))
    if any(v.shape != (len(ROUTES),) or not np.isfinite(v).all() for v in (weight, limit)):
        raise ValueError("Invalid limits")
    route, base, cross = evidence(x)
    idx = route.clip(0)
    if "tree" in config:
        selected = route >= 0
        z = model_score(x[selected], config["tree"])
        base[selected] += np.asarray(config["boost"])[route[selected]] * z
    margin = base + weight[idx] * cross - limit[idx]
    active = (route >= 0) & (margin > 0)
    if "counts" in config:
        active &= np.asarray([r["helped"] >= 2 for r in config["counts"]])[idx]
    return dict(route=route, base=base, cross=cross, margin=margin, active=active)


def recover(grid, peaks, x, config):
    info = decide(x, config)
    out = apply(grid, peaks, x[:, 0].astype(int), info["active"])
    return out, info
