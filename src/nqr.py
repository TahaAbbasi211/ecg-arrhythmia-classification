"""Residual native S decisions from rhythm-conditioned ventricular evidence."""

import numpy as np
from src.nqr_features import FIELDS as ALL, NAMES
from src.nqr_model import project

ROUTES = ("narrow", "short_cycle", "distinct")
FIELDS = [k for k in ALL if not k.startswith("residual_")] + ["ok", "vn", "vs", "score", "limit"]


def evidence(x, ok, model):
    vn, vs = project(x[:, : len(NAMES)], model).T
    d = dict(zip(ALL, x.T, strict=True), ok=ok, vn=vn, vs=vs)
    flank = np.minimum(d["next_shape"], d["prev_shape"])
    early, late = d["coupling"], d["pause"]
    shape = d["qrs"]
    v = d["near_v"]
    competition = d["near_n"].clip(0, 1)
    good = (
        ok
        & np.isfinite(x).all(axis=1)
        & (early > 0.4)
        & (early < 0.8)
        & (late > 0.96)
        & (flank > 0.82)
        & (d["scatter"] < 0.55)
    )
    narrow = (
        good
        & (d["width"] < 80)
        & (shape > 0.88)
        & (d["slope"] > 0.85)
        & (late > 1.29)
        & (early < 0.73)
        & (d["deviation"] < 0.17)
        & (d["echo"] >= 18)
        & (d["post_fit"] > 0.85)
        & (d["energy_rel"] < 1.17)
        & (d["scatter"] < 0.2)
        & (d["post_error"] < 0.045)
        & (competition < 0.95)
        & (d["noise"] < 0.014)
        & (d["pre_error"] < 0.1)
    )
    short = (
        good
        & (shape > 0.38)
        & (shape < 0.95)
        & (v > 0.8)
        & (d["matched_n"] == 0)
        & (d["pre_error"] < 0.18)
        & (d["cycle"] < 1.92)
        & (d["v_rate"] > 0.01)
        & (early < 0.74)
        & (early > 0.43)
        & (d["prev_shape"] > 0.91)
        & (late < 1.3)
        & (d["noise"] < 0.018)
        & (d["scatter"] < 0.48)
    )
    distinct = (
        good
        & (early < 0.77)
        & (late > 1.04)
        & (d["noise"] < 0.02)
        & (shape < 0.65)
        & (v > 0.92)
        & (d["matched_n"] == 0)
        & (d["width_rel"] > 1.1)
        & (d["pre_error"] < 0.14)
        & (flank > 0.945)
    )
    scores = np.column_stack(
        [
            10 * (flank - 0.98)
            + 0.045 * vn
            + 0.03 * vs
            + 0.08 * (late - 1.3)
            - 1.5 * d["post_error"]
            - 0.01 * competition,
            0.4 * vn + 0.35 * vs + 2 * (v - 0.9) + 0.25 * (flank - 0.9) - 0.2 * competition,
            2 * (v - 0.98)
            + 0.1 * vn
            + 0.08 * vs
            + 0.085 * np.log1p(d["matched_v"].clip(0, 8))
            + 2 * (flank - 0.97)
            - 0.2 * competition,
        ]
    )
    return np.column_stack([narrow, short, distinct]) & np.isfinite(scores), scores, d


def policy(grid, peaks, x, ok, cfg):
    p, pred = grid
    ids = np.flatnonzero(pred == 1)
    if len(p) != len(pred) or (np.diff(p) <= 0).any() or not np.array_equal(peaks, p[ids]):
        raise ValueError("Invalid timeline or residual calls")
    limits = np.asarray(cfg["limits"])
    if (
        limits.shape != (3,)
        or not np.isfinite(limits).all()
        or tuple(cfg["routes"]) != ROUTES
        or cfg["model"]["names"] != NAMES
    ):
        raise ValueError("Invalid decision calibration")
    if x.shape != (len(ids), len(ALL)) or ok.shape != (len(ids),):
        raise ValueError("Invalid features")
    grids = {"previous": grid}
    for name in ("unconditioned", "unpenalized", "strict", "adaptive"):
        key = name if name.startswith("un") else "full"
        gate, score, d = evidence(x, ok, cfg["model"][key])
        cut = limits + (0.025 if name == "strict" else 0)
        out = pred.copy()
        out[ids[(gate & (score > cut)).any(axis=1)]] = 2
        grids[name] = (p, out)
    route = np.argmax(np.where(gate, score - limits, -np.inf), axis=1)
    return grids, dict(
        d,
        eligible=gate.any(axis=1),
        route=route,
        score=score[np.arange(len(ids)), route],
        limit=limits[route],
    )
