"""Offline rhythm rescue. The input is one unlabeled ACP feature timeline."""

import numpy as np
from src.acp_policy import policy as prior, timing_routes


def evidence(a):
    grids, _ = prior(a)
    p, pred = grids["adaptive"]
    query = a["query"]
    active = pred[query] == 1
    regular, tail, irregular = timing_routes(a)
    timing = active & (regular | tail | irregular)
    measured = active & (a["coverage"] >= 12)
    repeat = False
    floor = 0.0
    if measured.sum() >= 12 and not bool(a["dense"]):
        floor = float(np.median(a["mad"][measured]))
        repeat = (
            np.median(a["repeat"][measured]) >= 0.18
            and np.median(a["ratio"][measured]) > 0.64
            and np.median(a["scatter"][measured]) > 0.035
        )
    # A less premature interval relative to the previous 40 s is weaker
    # evidence of S when ordinary incoming intervals are already dispersed.
    score = a["recent"] + np.maximum(floor, a["mad"])
    borderline = (
        measured
        & repeat
        & (a["ratio"] > 0.60)
        & (a["coupling"] > 0.63)
        & (a["recent"] > 0)
        & (a["future"] > 0)
        & ~timing
    )
    # Use a positive morphology match only for the weaker timing evidence.
    matched = (
        a["valid"]
        & (a["corr"] > 0.95)
        & (a["similarity"] > 0.75)
        & (a["compact"] > 0.80)
        & (a["members"] >= 12)
        & (a["scale"] >= 0.45)
        & (a["scale"] <= 2.25)
        & (a["before"] + a["after"] >= 1)
    )
    # Protect a changed pre-QRS window supported by both local templates
    # and an independent high S score, even with conflicting rhythm evidence.
    protected = (
        a["valid"]
        & (a["ms"] > 0.75)
        & (a["support"] >= 12)
        & (a["stability"] > 0.80)
        & (a["agreement"] > 0.90)
        & (a["maximum"] < 0.60)
    )
    supported = timing & (timing.sum() >= 3)
    eligible = borderline & matched & ~protected
    reason = np.select([regular, tail, irregular], ["regular", "tail", "irregular"], default="variable")
    return (p, pred), dict(
        score=score,
        timing=timing,
        supported=supported & ~protected,
        eligible=eligible,
        borderline=borderline,
        matched=matched,
        protected=protected,
        floor=floor,
        reason=reason,
    )


def cutoff(maxima):
    """Smallest hundredth at or above every patient's largest protected score."""
    scores = np.asarray(maxima, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Expected finite patient maxima")
    return max(0.80, np.ceil(scores.max() * 100) / 100)


def policy(a, threshold):
    if not np.isfinite(threshold) or threshold < 0.80:
        raise ValueError("Invalid frozen rhythm threshold")
    (p, pred), d = evidence(a)
    query = a["query"]
    elevated = d["score"] > threshold
    suppress = d["supported"] | (d["eligible"] & elevated)

    def apply(mask):
        labels = pred.copy()
        labels[query[mask]] = 4
        return p, labels

    return dict(
        previous=(p, pred),
        timing_only=apply(d["timing"]),
        ungated=apply(d["timing"] | (d["borderline"] & elevated)),
        conservative=apply(d["supported"] | (d["eligible"] & (d["score"] > threshold + 0.01))),
        adaptive=apply(suppress),
    ), dict(d, suppress=suppress)
