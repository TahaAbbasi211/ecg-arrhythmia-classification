"""Expand remaining S calls for selective, automatic S-to-N reclassification."""

import numpy as np
from scipy.special import expit
from src.lrc import policy as prior

BASE = (
    "recent",
    "future",
    "ratio",
    "coupling",
    "l",
    "mad",
    "scatter",
    "repeat",
    "nearby",
    "repeats",
    "pcorr",
    "similarity",
    "minimum",
    "maximum",
    "scale",
    "stability",
    "agreement",
    "corr",
)
RELATIVE = (
    "recent",
    "future",
    "ratio",
    "coupling",
    "rr",
    "mad",
    "nearby",
    "pcorr",
    "similarity",
    "scale",
)
COLUMNS = BASE + tuple("relative_" + f for f in RELATIVE)


def features(d):
    """Leave out patient identity, absolute RR and waveform amplitudes."""
    x = np.column_stack([d[f] for f in BASE])
    usable = (d["segment"] >= 0) & np.isfinite(x).all(1) & np.isfinite(d["rr"])
    relative = np.zeros((len(x), len(RELATIVE)))
    if usable.any():
        sample = np.column_stack([d[f][usable] for f in RELATIVE])
        lo, mid, hi = np.quantile(sample, [0.25, 0.50, 0.75], axis=0)
        relative[usable] = np.clip((sample - mid) / np.maximum(hi - lo, 0.025), -3, 3)
    return np.column_stack((x, relative))


def observations(a, previous):
    grids, state = prior(a, previous)
    p, pred = grids["adaptive"]
    keep = ~state["suppress"]
    d = {k: v[keep] for k, v in state.items() if k != "x"}
    if not np.array_equal(p[pred == 1], d["peaks"]):
        raise ValueError("Inconsistent remaining S calls")
    return (p, pred), d


def confidence(x, model):
    if model["columns"] != list(COLUMNS):
        raise ValueError("Unexpected feature order")
    center, scale = [np.asarray(model[k], float) for k in ("center", "scale")]
    coef = np.asarray(model["coef"], float)
    if (
        center.shape != (x.shape[1],)
        or center.shape != scale.shape
        or (scale <= 0).any()
        or coef.ndim != 2
        or coef.shape[0] < 3
        or coef.shape[1] != x.shape[1] + 1
        or not all(np.isfinite(v).all() for v in (center, scale, coef))
    ):
        raise ValueError("Invalid rhythm model")
    z = np.clip((x - center) / scale, -3, 3)
    votes = expit(z @ coef[:, :-1].T + coef[:, -1])
    return np.quantile(votes, [0.10, 0.50, 0.90], axis=1)


ROUTES = ("cycles", "isolated", "clustered")


def candidates(d):
    """Allow repeated short-long cycles beyond the earlier fixed excursion limit."""
    n = len(d["peaks"])
    scatter = float(np.median(d["scatter"])) if n else 0.0
    common = (
        (d["segment"] >= 0)
        & (d["corr"] > 0.95)
        & d["valid"]
        & (d["similarity"] > 0.65)
        & (d["scale"] >= 0.40)
        & (d["scale"] <= 2.25)
        & (d["compact"] > 0.80)
        & ~d["protected"]
        & (d["members"] >= 12)
        & (d["ms"] < 0.75)
        & (scatter < 0.10)
    )
    cycles = (
        common
        & (d["size"] >= 3)
        & (d["nearby"] >= 3)
        & (d["repeats"] >= 2)
        & (d["stability"] > 0.85)
        & (d["agreement"] > 0.90)
        & (d["pcorr"] > 0.35)
        & (d["similarity"] > 0.80)
        & (d["ratio"] > 0.50)
        & (d["coupling"] > 0.50)
    )
    variable = (
        common
        & (d["recent"] > 0.66)
        & (d["recent"] < 0.90)
        & (d["future"] > 0.60)
        & (d["pcorr"] > 0.55)
        & (d["size"] >= 2)
        & (d["rr"] > 0.50)
        & (d["center"] > 0.60)
        & (d["excursions"] >= 0.09)
        & (d["excursions"] <= 0.40)
        & (d["stability"] > 0.75)
        & (d["maximum"] > 0.60)
        & (n >= 8 and np.median(d["repeat"]) >= 0.18)
    )
    return np.stack((cycles, variable & (d["density"] < 3), variable & (d["density"] >= 3)))


def scores(d, model):
    low, mid, high = confidence(features(d), model)
    scatter = float(np.median(d["scatter"])) if len(low) else 0.0
    cycles = low + 0.05 * d["density"] - 0.15 * d["scale"] - 0.50 * scatter
    mixed = low + 0.5 * (np.minimum(d["future"], 1) + d["pcorr"] + np.minimum(d["rr"], 0.85))
    return dict(
        low=low, mid=mid, high=high, masks=candidates(d), evidence=np.stack((cycles, mixed, mixed))
    )


def policy(a, frozen):
    (p, pred), d = observations(a, frozen["previous"])
    s = scores(d, frozen["model"])
    cuts = np.asarray(frozen["limits"], float)
    if cuts.shape != (len(ROUTES),) or not np.isfinite(cuts).all() or (cuts <= 0).any():
        raise ValueError("Invalid confidence thresholds")
    margin = np.where(s["masks"], s["evidence"] - cuts[:, None], -np.inf)
    strongest = margin.argmax(axis=0)
    excess = margin.max(axis=0)
    eligible = s["masks"].any(axis=0)
    correct = excess > 0
    ix = np.flatnonzero(pred == 1)

    def apply(mask):
        new = pred.copy()
        new[ix[mask]] = 0
        return p, new

    return dict(
        previous=(p, pred),
        restricted=apply(correct & d["eligible"]),
        conservative=apply(excess > 0.025),
        adaptive=apply(correct),
    ), dict(d, **s, expanded=eligible, route=np.array(ROUTES)[strongest], margin=excess, correct=correct)
