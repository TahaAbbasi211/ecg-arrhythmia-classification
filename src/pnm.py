"""Recall-constrained verification of V calls on the fixed LQR grid."""

import numpy as np
from src.pnm_features import FIELDS
from src.lqr_policy import model_score

ROUTES = (
    "dominant",
    "regular",
    "similar",
    "short_tail",
    "weak",
    "rough",
    "duplicate",
    "diffuse",
    "repetitive",
    "isolated_normal",
)
TASKS = ("ventricular", "normal", "artifact")


def scores(x, model):
    if model["fields"] != FIELDS:
        raise ValueError("Incompatible morphology features")
    return np.column_stack([model_score(x, model["models"][k]) for k in TASKS])


def evidence(x, z, owners=None):
    if (
        x.ndim != 2
        or x.shape[1] != len(FIELDS)
        or z.shape != (len(x), 3)
        or not np.isfinite(x).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("Invalid morphology scores")
    f = dict(zip(FIELDS, x.T, strict=True))
    v, n, a = z.T
    pre, post = f["pre"], f["post"]
    early = f["early"]
    before, after = f["relative_before"], f["relative_after"]
    focus = f["focus"]
    sim = f["n_fit"]
    recurring = f["v_third"]
    gain = f["gain"]
    # Detect a recurring wide mode with short secondary detections. Compute
    # this per recording, including when calibrating on concatenated data.
    pattern = (
        (f["v_support"] > 0.50)
        & (sim > 0.87)
        & (f["short_post"] > 0.08)
        & (recurring > 0.94)
        & (f["width"] >= 76)
        & (focus > 0.85)
    )
    if owners is None:
        repeated = pattern.sum() >= max(50, len(x) * 0.15)
    else:
        if owners.shape != (len(x),):
            raise ValueError("Misaligned patient identifiers")
        _, idx, count = np.unique(owners, return_inverse=True, return_counts=True)
        repeated = (np.bincount(idx, weights=pattern) >= np.maximum(50, count * 0.15))[idx]
    # Preserve early beats in either timing model when the V complex has
    # substantial slope. Rejected deflections are never relabeled normal.
    protected = ((early < 0.74) | (before < 0.74)) & (f["slope"] > 0.58) & (pre > 0.26)
    late = (early > 0.8) & (before > 0.8) & (pre > 0.35)
    patterned = (f["fraction"] > 0.10) & (f["short_post"] > 0.04) & (f["v_support"] > 0.25)
    dominant = late & patterned & (sim > 0.86) & (recurring > 0.94) & (focus > 0.86)
    regular = late & (sim > 0.95) & (abs(before - 1) < 0.18) & (abs(after - 1) < 0.23) & (focus > 0.87)
    similar = late & (sim > 0.96) & (f["n_third"] > 0.90) & (focus > 0.9)
    tail = late & (post < 0.32) & (f["right"] == 4) & (sim > 0.78) & (focus > 0.85)
    weak = (f["slope"] < 0.56) & (gain < 0.85) & (pre < 0.48)
    rough = (focus < 0.75) | (f["noise"] > 0.04) | (f["hf"] > 0.05)
    duplicate = (pre < 0.32) & (post > pre) & (f["left_ratio"] > 1.3)
    diffuse = late & (focus > 0.80) & (sim > 0.80) & (f["fraction"] > 0.06)
    route = np.full(len(x), -1, int)
    masks = [dominant, regular, similar, tail, weak, rough, duplicate, diffuse]
    for i, mask in enumerate(masks):
        route[mask & (route < 0) & ~protected] = i
    isolated = late & (sim > 0.965) & (focus > 0.9) & (f["n_support"] > 0.10) & (f["v_support"] < 0.05)
    route[isolated & ~protected] = 9
    broad = (
        repeated
        & ~protected
        & (early > 0.74)
        & (before > 0.75)
        & (pre > 0.32)
        & (sim > 0.80)
        & (focus > 0.78)
        & (f["width"] >= 64)
        & (recurring > 0.80)
    )
    route[broad] = 8
    rhythm = np.clip(1 - abs(before - 1) * 3, -1, 1) + 0.5 * np.clip(1 - abs(after - 1) * 3, -1, 1)
    consensus = np.clip((sim - 0.90) * 10, -1, 1) + np.clip((recurring - 0.94) * 12, -1, 1)
    normal = n - 0.65 * v - 0.5 * a + rhythm + consensus
    reject = (
        -v
        + np.maximum(n, a) * 0.5
        + np.where((route <= 3) | (route == 7), rhythm + consensus, np.clip(1 - f["slope"], -1, 1))
    )
    reject[broad] = (-v + 0.25 * n + rhythm + consensus)[broad]
    normal[broad] = (-a + 0.25 * n + 0.5 * rhythm + consensus)[broad]
    return dict(route=route, normal=normal, reject=reject, protected=protected)


def decide(x, z, cfg, owners=None):
    if tuple(cfg["routes"]) != ROUTES:
        raise ValueError("Changed route order")
    details = evidence(x, z, owners)
    ix = details["route"].clip(0)
    for name in ("normal", "reject"):
        cutoff = np.asarray(cfg[name], float)
        if cutoff.shape != (len(ROUTES),) or not np.isfinite(cutoff).all():
            raise ValueError("Invalid risk limits")
        details[name + "_margin"] = details[name] - cutoff[ix]
    active = (details["route"] >= 0) & (details["reject_margin"] > 0)
    normal = active & (details["normal_margin"] > 0) & ((ix <= 3) | (ix >= 7))
    return dict(details, active=active, restore=normal)


def apply(grid, peaks, info, restore=True):
    p, q = grid
    active = info["active"]
    normal = info["restore"]
    if (
        p.ndim != 1
        or q.shape != p.shape
        or not np.isfinite(p).all()
        or (np.diff(p) <= 0).any()
        or peaks.ndim != 1
        or (np.diff(peaks) <= 0).any()
        or active.shape != peaks.shape
        or normal.shape != peaks.shape
        or active.dtype != bool
        or normal.dtype != bool
        or (normal & ~active).any()
    ):
        raise ValueError("Invalid beat decisions")
    ix = np.searchsorted(p, peaks)
    if (ix >= len(p)).any() or not np.array_equal(p[ix], peaks) or (q[ix] != 2).any():
        raise ValueError("Can only verify existing V calls")
    output = q.copy()
    output[ix[active]] = 4
    if restore:
        output[ix[normal]] = 0
    return p, output
