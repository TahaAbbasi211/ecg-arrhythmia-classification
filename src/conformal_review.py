"""Patient-block split conformal sets and selective review of frozen F calls."""

from math import ceil
import numpy as np
from src.temporal_review import evidence, design, predict


def proposals(x, z, p, valid, ranks, model):
    """Use no reference labels. Missing dual-lead support forces review."""
    ev = evidence(x, z, p, valid, ranks, 0)
    ids = ev["ids"]
    confidence = np.full(len(p), np.nan)
    f = predict(model, design(ev, "full"))[:, 2]
    confidence[ids] = np.sqrt(f * ranks[ids].min(axis=1))
    return {
        int(i): float(confidence[i]) if np.isfinite(confidence[i]) else None
        for i in np.flatnonzero(p == 3)
    }


def fit(groups, alpha=0.1, budget=0.1):
    """One block per distinct patient with evaluable proposals. Q is unscored."""
    if not 0 < alpha < 1 or not 0 < budget < 1:
        raise ValueError("Invalid error budget")
    maxima, errors = [], {}
    for calls in groups.values():
        valid = [(s, y) for s, y in calls if s is not None and y != 4]
        if not valid:
            continue
        if any(not 0 <= s <= 1 or y not in (0, 1, 2, 3, 5) for s, y in valid):
            raise ValueError("Bad calibration observation")
        maxima.append(max(1 - s if y == 3 else s for s, y in valid))
        for s, y in valid:
            if y != 3:
                errors[s] = errors.get(s, 0.0) + 1 / len(valid)
    n = len(maxima)
    if not n:
        raise ValueError("No calibration patients")
    k = ceil((n + 1) * (1 - alpha))
    q = sorted(maxima)[k - 1] if k <= n else 1.0
    # Loss per patient is retained false F divided by original scored proposals.
    # A strict cutoff removes all errors at a tied score simultaneously.
    total = sum(errors.values())
    threshold = 1.0
    for s in sorted({0.0, *errors}):
        total -= errors.get(s, 0.0)
        if (1 + total) / (n + 1) <= budget:
            threshold = s
            break
    return dict(
        patients=n,
        alpha=alpha,
        budget=budget,
        rank=k,
        q=q,
        threshold=threshold,
        corrected_risk=(1 + sum(w for s, w in errors.items() if s > threshold)) / (n + 1),
    )


def decide(score, policy, mode="combined"):
    if mode not in ("combined", "sets", "risk"):
        raise ValueError("Unknown selector")
    if score is None:
        return "unscored", "REVIEW"
    q, threshold = policy["q"], policy["threshold"]
    if not all(0 <= v <= 1 for v in (score, q, threshold)):
        raise ValueError("Invalid conformal score or threshold")
    labels = ("empty", "other", "F", "other|F")[int(score <= q) + 2 * int(1 - score <= q)]
    keep = (mode == "risk" or labels == "F") and (mode == "sets" or score > threshold)
    return labels, "F" if keep else "REVIEW"


def select(calls, policy, mode="combined"):
    """Optionally cap automatic calls in one offline recording, including unknown references."""
    selector = "combined" if mode == "capped" else mode
    decisions = {i: decide(score, policy, selector) for i, score in calls.items()}
    if mode == "capped":
        limit = int(sum(s is not None for s in calls.values()) * policy["budget"])
        kept = [i for i, (_, action) in decisions.items() if action == "F"]
        kept.sort(key=lambda i: (-calls[i], i))
        for i in kept[limit:]:
            decisions[i] = decisions[i][0], "REVIEW"
    return decisions
