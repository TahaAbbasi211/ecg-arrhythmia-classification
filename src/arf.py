"""Adaptive fusion of patient-specific templates and cross-patient distances."""

import numpy as np

ROUTES = ("repeated", "broad", "large")
FIELDS = "l r relative width local_fit v_support v_match seeds fraction consensus v_distance contrast weight local penalty score limit tail".split()


def retrieval_weight(d):
    support = d["v_support"]
    # Distant V donors and reliable within-record repetition reduce archive influence.
    proximity = 1 / (1 + (d["v_distance"] / 0.7) ** 2)
    agreement = np.clip(d["consensus"], 0, 1) * support / (support + 10)
    return proximity * (1 - 0.75 * agreement)


def evidence(d, burden):
    gap = abs(d["l"] + d["r"] - 2)
    quality = (
        d["safe"]
        & (d["snr"] > 4)
        & (d["displacement"] <= 0.04)
        & (d["band1"] > 3)
        & (d["anchors"] >= 25)
        & (d["l"] > 0.4)
        & (d["l"] < 0.94)
        & (d["r"] > 1.05)
        & (d["r"] < 2)
        & (d["jitter"] < 0.07)
    )
    stable = (
        quality
        & (gap < 0.22)
        & (d["scatter"] < 0.15)
        & (d["seeds"] >= 5)
        & (d["fraction"] > 0.35)
        & (d["consensus"] > 0.8)
        & (d["coupling"] >= 2)
    )
    repeated = stable & (d["v_match"] > 0.95) & (d["v_support"] >= 8) & (d["local_fit"] < 0.96)
    broad = stable & (d["width"] > 1.15) & (d["local_fit"] < 0.97) & (d["seed_fit"] > 0.8)
    # Long pauses can fail the compensatory timing test. Require both a large
    # complex and matching independent proposals before considering this path.
    large = (
        quality
        & (d["v_support"] >= 3)
        & (d["v_match"] > 0.94)
        & (d["relative"] > 1.25)
        & (d["width"] > 1.1)
        & (d["local_fit"] < 0.93)
    )
    strength = np.clip(d["v_support"] / 40, 0, 1)
    local = np.column_stack(
        [
            d["consensus"]
            + d["v_match"]
            + 0.65 * np.clip(1 - d["derivative"], 0, 0.15)
            + 0.4 * strength
            + 0.4 * d["fraction"]
            - 0.35 * abs(d["pcorr"])
            - 0.5 * gap,
            d["consensus"] + d["fraction"] + 0.35 * np.minimum(d["width"], 2) - gap,
            0.5 * np.minimum(d["relative"], 3)
            + 0.25 * np.minimum(d["width"], 2)
            + 0.4 * (d["call"] == 2)
            + d["v_match"]
            + 0.4 * d["consensus"]
            - 0.15 * (d["seeds"] < 2),
        ]
    )
    weight = retrieval_weight(d)
    penalty = np.broadcast_to(0.16 * np.log1p(burden), len(gap))
    score = local + (weight * d["contrast"] - penalty)[:, None]
    valid = np.column_stack([repeated, broad, large]) & np.isfinite(score)
    return score, valid, local, weight, penalty


def policy(grid, d, frozen):
    p, pred = grid
    ix = np.flatnonzero(pred == 1)
    threshold = np.array(frozen["limits"])
    score, valid, local, weight, penalty = evidence(d, len(ix))
    if (
        len(p) != len(pred)
        or score.shape != (len(ix), 3)
        or threshold.shape != (3,)
        or not np.isfinite(threshold).all()
        or tuple(frozen["routes"]) != ROUTES
    ):
        raise ValueError("Invalid timeline or calibration")
    margin = np.where(valid, score - threshold, -np.inf)
    route = margin.argmax(axis=1)
    top = margin.max(axis=1)
    best = (np.arange(len(ix)), route)
    # Tail rank among calibration patients with eligible negatives on this route.
    # It measures extremeness, not the probability that a beat is ventricular.
    tail = np.ones(len(ix))
    for j, name in enumerate(ROUTES):
        maxima = np.asarray(frozen["maxima"][name])
        if not len(maxima) or not np.isfinite(maxima).all():
            raise ValueError("Missing patient maxima")
        active = valid[:, j] & (route == j)
        tail[active] = (1 + (maxima >= score[active, j, None]).sum(1)) / (1 + len(maxima))
    out = {"previous": grid}
    for name, value in (
        ("fixed", local + (d["contrast"] - penalty)[:, None]),
        ("local_only", local - penalty[:, None]),
        ("no_burden", score + penalty[:, None]),
        ("strict", score - 0.1),
        ("adaptive", score),
    ):
        new = pred.copy()
        new[ix[(valid & (value > threshold)).any(axis=1)]] = 2
        out[name] = (p, new)
    return out, dict(
        d,
        eligible=valid.any(axis=1),
        route=route,
        weight=weight,
        penalty=penalty,
        local=local[best],
        score=score[best],
        limit=threshold[route],
        tail=tail,
        margin=top,
    )
