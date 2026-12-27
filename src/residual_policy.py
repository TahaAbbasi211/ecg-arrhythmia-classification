"""Rank only parent N detections in a single recording or grouped patient."""

import numpy as np

COLUMNS = ("teacher", "distilled", "hard", "no_residual")
RANKERS = ("combined", *COLUMNS, "ensemble")


def rankings(s):
    if s.ndim != 2 or s.shape[1] != len(COLUMNS) or not ((s >= 0) & (s <= 1)).all():
        raise ValueError("Invalid student or teacher score")
    t, d, h, r = s.T
    return dict(
        combined=np.sqrt(t * d),
        teacher=t,
        distilled=d,
        hard=h,
        no_residual=r,
        ensemble=np.cbrt(t * d * r),
    )


def top(base, score, cap=5):
    ids = np.flatnonzero(base == 0)
    return ids[np.argsort(-score[ids], kind="stable")[:cap]]


def select(ids, score, rule):
    """Stop when evidence is weak or drops relative to this patient's top detection."""
    if not len(ids):
        return ids
    floor, fraction = rule
    return ids[score[ids].astype(float) >= max(floor, fraction * float(score[ids[0]]))]


def queues(base, s, cfg):
    if base.ndim != 1 or len(base) != len(s) or not np.isin(base, [0, 1, 2, 3, 4, 6]).all():
        raise ValueError("Invalid comparator")
    scores = rankings(s)
    result = {}
    for name in RANKERS:
        score = scores[name]
        ids = top(base, score)
        result[name + "_fixed"] = ids[:3]
        result[name] = select(ids[:3], score, cfg["rules"][name])
    # Coverage control: preserve the first high-ranked teacher proposal before filling slots.
    candidates = result["teacher_fixed"][:1]
    reserve = candidates[scores["teacher"][candidates] >= 0.2]
    result["coverage"] = np.array(list(dict.fromkeys([*reserve, *result["ensemble"]]))[:3], int)
    score = scores["combined"]
    ids = top(base, score)
    result["fixed5"] = ids
    result["compact"] = select(ids[:3], score, cfg["compact"])
    result["automatic"] = select(ids[:1], score, [cfg["auto"], 0])
    result["confidence_only"] = select(ids[:1], score, [0.90, 0])
    return result


def fallback(chosen, s):
    """Exploratory rule after inspecting SVDB. Retain moderate teacher-only proposals."""
    if len(chosen["combined"]):
        return chosen["combined"], "combined"
    ids = chosen["teacher_fixed"]
    teacher = rankings(s)["teacher"]
    if len(ids) and teacher[ids[0]] >= 0.30:
        return select(ids, teacher, (0.20, 0.50)), "teacher"
    return ids[:0], "teacher"
