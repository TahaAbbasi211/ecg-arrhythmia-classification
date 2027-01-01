"""Cross-patient morphology evidence and cycle-conditioned S-to-V decisions."""

import numpy as np
from scipy.spatial.distance import cdist
from src.cmr import blend
from src.ncv import FIELDS

ROUTES = ("amplified", "broad", "inserted", "repeated")
MODES = ("adaptive", "local", "pooled", "uncoupled")
MORPH = "width span amp shape slope pre post noise".split()


def embedding(x):
    """Timing-free descriptor relative to predicted normal templates."""
    f = dict(zip(FIELDS, x.T, strict=True))
    z = np.column_stack([f[n] for n in MORPH])
    z[:, 1:3] = np.log(z[:, 1:3].clip(0.1, 10))
    return z / np.array([24, 0.48, 0.35, 0.3, 0.38, 0.04, 0.05, 0.01])


def retrieve(z, patient, bank):
    """Mean distance to the three nearest different patients per class."""
    result = []
    for group in ("control", "ventricular"):
        centers = np.asarray(bank[group]["centers"], float)
        owners = np.asarray(bank[group]["owners"])
        if (
            centers.shape != (len(owners), len(MORPH))
            or not np.isfinite(centers).all()
            or len(np.unique(owners)) < 4
            or (owners[1:] < owners[:-1]).any()
        ):
            raise ValueError("Invalid prototype bank")
        people, index = np.unique(owners, return_index=True)
        distances = np.empty(len(z))
        for start in range(0, len(z), 256):
            sl = slice(start, start + 256)
            near = np.minimum.reduceat(cdist(z[sl], centers), index, axis=1)
            near[patient[sl, None] == people] = np.inf
            distances[sl] = np.partition(near, 2, axis=1)[:, :3].mean(1)
        result.append(distances)
    return np.column_stack(result)


def components(x, ok, patient, bank):
    if (
        ok.shape != (len(x),)
        or ok.dtype != bool
        or x.shape != (len(ok), len(FIELDS))
        or patient.shape != ok.shape
    ):
        raise ValueError("Misaligned features")
    finite = np.isfinite(x).all(1)
    x = np.where(finite[:, None], x, 0.0)
    f = dict(zip(FIELDS, x.T, strict=True))
    early, late = f["coupling"], f["pause"]
    amp, width, noise = f["amp"], f["width"], f["noise"]
    pre, post = f["pre"], f["post"]
    # NCV keeps the aligned three-beat SPV view when its five-beat view is missing.
    base = (
        finite
        & (f["rate"] > 0.4)
        & (f["rate"] < 2.1)
        & (early > 0.24)
        & (early < 0.91)
        & (late > 0.36)
        & (late < 1.65)
        & (noise < 0.03)
        & (amp > 0.25)
        & (width > 0)
    )
    # Express the two intervals in total-cycle and within-cycle coordinates.
    cycle = early + late
    share = early / cycle.clip(0.1)
    drift = abs(f["after"] - 1)
    q = f["query"]
    recurrent = blend(
        (f["v_match"] - 0.965) / 0.025, (f["v_count"] - 3) / 4, (f["context_match"] - 0.935) / 0.035
    )
    regular = blend((0.22 - abs(cycle - 2)) / 0.105, (0.47 - share) / 0.05, (0.18 - drift) / 0.105)
    compressed = blend(
        (0.23 - abs(cycle - 1.36)) / 0.12, (0.69 - share) / 0.10, (f["tail"] - 0.80) / 0.08
    )
    high = (
        (amp - 1.26) / 0.14,
        (2.25 - amp) / 0.30,
        (58 - width) / 9,
        (0.036 - pre) / 0.012,
        (post - 0.033) / 0.014,
        (0.086 - post) / 0.021,
        (0.011 - noise) / 0.004,
        (0.994 - q) / 0.03,
        (q - 0.89) / 0.05,
        (f["tail"] - 0.79) / 0.12,
        (early - 0.635) / 0.08,
        recurrent,
        (f["v_count"] - 6) / 4,
    )
    wide = (
        (np.minimum(f["left"], f["right"]) - 0.965) / 0.02,
        (13 - f["support"]) / 4,
        np.where(ok, (f["v_match"] - 0.94) / 0.03, (f["fit_v"] - 0.9) / 0.04),
        (0.78 - amp) / 0.14,
        (amp - 0.34) / 0.17,
        (width - 72) / 16,
        (f["span"] - 1.35) / 0.32,
        (0.062 - pre) / 0.024,
        (post - 0.025) / 0.016,
        (0.075 - post) / 0.022,
        (0.014 - noise) / 0.005,
        (0.81 - f["shape"]) / 0.18,
        (0.79 - f["slope"]) / 0.22,
        (f["fit_v"] - 0.90) / 0.05,
        (f["support"] - 2) / 3,
        (0.65 - early) / 0.09,
        (0.25 - drift) / 0.12,
    )
    insertion = (
        (60 - f["support"]) / 20,
        (0.90 - f["fit_v"]) / 0.12,
        (0.17 - abs(f["before"] - 1)) / 0.09,
        (0.19 - drift) / 0.09,
        (f["phase_match"] - 2) / 3,
        (f["context_match"] - 0.94) / 0.035,
        (q - 0.88) / 0.055,
        (0.99 - q) / 0.014,
        (width - 45) / 13,
        (0.24 - abs(f["span"] - 1)) / 0.12,
        (amp - 0.77) / 0.18,
        (1.42 - amp) / 0.24,
        (0.055 - pre) / 0.025,
        (0.04 - post) / 0.018,
        (0.015 - noise) / 0.007,
    )
    repeated = (
        (np.minimum(f["left"], f["right"]) - 0.935) / 0.03,
        (0.23 - abs(f["before"] - 1)) / 0.10,
        (f["tail"] - 0.75) / 0.12,
        (0.18 - drift) / 0.09,
        (f["v_match"] - 0.95) / 0.033,
        (f["v_count"] - 3) / 4,
        (f["phase_match"] - 2) / 4,
        (f["context_match"] - 0.94) / 0.035,
        (0.91 - q) / 0.13,
        (width - 57) / 19,
        (f["span"] - 1.14) / 0.30,
        (0.075 - pre) / 0.025,
        (0.105 - post) / 0.04,
        (0.013 - noise) / 0.006,
    )
    morphology = (high, wide, insertion, repeated)
    timing = (
        (np.maximum(regular, compressed),),
        (
            (0.18 - abs(early * f["rate"] - 0.58)) / 0.095,
            (0.24 - abs(late * f["rate"] - 1.42)) / 0.15,
            (0.50 - share) / 0.09,
        ),
        ((0.155 - abs(cycle - 1.05)) / 0.08, (0.105 - abs(share - 0.47)) / 0.06),
        ((0.28 - abs(cycle - 2)) / 0.14, (0.44 - share) / 0.085),
    )
    raw = np.column_stack([blend(*m, *t) for m, t in zip(morphology, timing, strict=True)])
    valid = base[:, None] & np.column_stack([ok, ok | ((f["left"] > 0.9) & (f["right"] > 0.9)), ok, ok])
    distance = retrieve(embedding(x), patient, bank)
    # Shrink transfer evidence for unfamiliar morphologies and require a larger
    # margin when estimated timing or local signal quality is unstable.
    control, ventricular = distance.T
    transfer = np.tanh(control - ventricular) - 0.3 * np.maximum(0, ventricular - 2)
    penalty = 0.08 * np.clip(noise / 0.009, 0, 3) + 0.06 * np.clip(f["variability"] / 0.09, 0, 3)
    return dict(
        raw=raw,
        uncoupled=np.column_stack([blend(*m) for m in morphology]),
        valid=valid,
        transfer=transfer,
        penalty=penalty,
        distance=distance,
        cycle=cycle,
        share=share,
    )


def adjusted(d, mode):
    if mode not in MODES:
        raise ValueError("Invalid comparison")
    score = d["uncoupled"] if mode == "uncoupled" else d["raw"]
    if mode != "local":
        score = score + 0.32 * d["transfer"][:, None]
    return score if mode == "pooled" else score - d["penalty"][:, None]


def decide(d, limits, mode="adaptive"):
    threshold = np.asarray(limits, float)
    if threshold.shape != (len(ROUTES),) or not np.isfinite(threshold).all():
        raise ValueError("Invalid margins")
    margins = adjusted(d, mode) - threshold
    valid = d["valid"] & np.isfinite(margins)
    margin = np.where(valid, margins, -np.inf)
    return dict(
        route=margin.argmax(1), eligible=valid.any(1), margin=margin.max(1), active=(margin > 0).any(1)
    )


def policy(grid, peaks, x, ok, person, cfg):
    p, pred = grid
    if (
        p.ndim != 1
        or p.shape != pred.shape
        or not np.isfinite(p).all()
        or (np.diff(p) <= 0).any()
        or not np.array_equal(peaks, p[pred == 1])
        or len(x) != len(peaks)
        or tuple(cfg["routes"]) != ROUTES
        or not person
    ):
        raise ValueError("Invalid timeline or configuration")
    patient = np.repeat(person.removeprefix("icentia-"), len(x))
    data = components(x, ok, patient, cfg["bank"])
    info = decide(data, cfg["limits"]["adaptive"])
    out = pred.copy()
    out[np.flatnonzero(pred == 1)[info["active"]]] = 2
    return (p, out), info, data
