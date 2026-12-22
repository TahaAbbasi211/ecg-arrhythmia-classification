"""Thresholds are selected on development predictions only. V always stays fixed."""

from itertools import product
import numpy as np
from src.p_region import P_NAMES, RR_WIDTH
from scripts.s_select import counts, qualifies, summary

LOW = (0.001, 0.01, 0.05, 0.15, 0.3)
HIGH = (0.6, 0.75, 0.9, 0.98, 0.999)
PROMOTE = (0.25, 0.4, 0.55, 0.7, 0.85, 0.95, 0.99)
DEMOTE = (0.01, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6)


def original(scores):
    return scores.argmax(1), scores[:, 1] / (scores[:, 0] + scores[:, 1])


def decide(scores, prob, setting):
    base, conditional = original(scores)
    low, high, up, down = setting
    if not (0 < low < 0.5 < high < 1 and 0 < down <= up < 1):
        raise ValueError("Invalid thresholds")
    if prob.shape != base.shape or not ((prob >= 0) & (prob <= 1)).all():
        raise ValueError("Invalid classifier scores")
    out = base.copy()
    out[(base == 0) & (conditional >= low) & (prob >= up)] = 1
    out[(base == 1) & (conditional <= high) & (prob < down)] = 0
    return out


def changes(scores, prob, y, missed):
    """Count disjoint promotions and demotions once for each grid axis."""
    base, c = original(scores)
    baseline = counts(y, base, missed)

    def change(mask, sign):
        n = np.bincount(y[mask], minlength=6)
        delta = np.zeros((5, 5), dtype=int)
        delta[:, 1] = sign * n[[0, 1, 2, 3, 5]]
        delta[:, 0] = -delta[:, 1]
        return delta

    up = {
        (low, u): change((base == 0) & (c >= low) & (prob >= u), 1) for low, u in product(LOW, PROMOTE)
    }
    down = {(h, t): change((base == 1) & (c <= h) & (prob < t), -1) for h, t in product(HIGH, DEMOTE)}
    return baseline, up, down


def screen(sources):
    tables = [changes(*args) for args in sources]
    references = [summary(b) for b, _, _ in tables]
    eligible = []
    fallback = []
    for low, h, u, t in product(LOW, HIGH, PROMOTE, DEMOTE):
        if t > u:
            continue
        reports = []
        for baseline, up, down in tables:
            delta = up[low, u] + down[h, t]
            reports.append(
                summary(dict(matched=baseline["matched"] + delta[:4, :4], full=baseline["full"] + delta))
            )
        gains = [r["full"]["S_f1"] - b["full"]["S_f1"] for b, r in zip(references, reports)]
        ok = all(qualifies(b, r) for b, r in zip(references, reports))
        row = dict(
            setting=[low, h, u, t], min_gain=min(gains), mean_gain=float(np.mean(gains)), sources=reports
        )
        (eligible if ok else fallback).append(row)
    best = max(eligible or fallback, key=lambda row: (row["min_gain"], row["mean_gain"]))
    return dict(
        eligible=len(eligible), searched=len(eligible) + len(fallback), best=best, baseline=references
    )


def protected_score(scores, prob, f, floor):
    """Freeze decisions outside the eligible QRS morphology range, in either direction."""
    if floor is None:
        return prob
    col = RR_WIDTH + P_NAMES.index("qrs_corr")
    return np.where(f[:, col] >= floor, prob, (scores.argmax(1) == 1).astype(float))
