"""Review a V/F-only mixture decision using two independent multirate fits."""

import numpy as np
from src.vft_decision import blend


def correct(previous, vf, first, second, rule):
    low, high, alpha = rule
    if not 0 <= low < high <= 1 or previous.shape != (len(vf),):
        raise ValueError("Invalid multi-rate rule")
    base = vf.argmax(1)
    pair = np.isin(base, [2, 3])
    if not np.isin(previous[pair], [2, 3]).all() or not np.array_equal(base[~pair], previous[~pair]):
        raise ValueError("Invalid V/F parent")
    a, b = (blend(p, vf, alpha) for p in (first, second))
    out = previous.copy()
    if low > 0:
        out[(previous == 3) & (np.maximum(a, b) <= low)] = 2
    if high < 1:
        out[(previous == 2) & (np.minimum(a, b) >= high)] = 3
    return out


def variants(previous, vf, scores, rule):
    out = {name: correct(previous, vf, p, p, rule) for name, p in scores.items()}
    a, b = scores["full"], scores["replicate"]
    out["multirate"] = correct(previous, vf, a, b, rule)
    out["unblended"] = correct(previous, vf, a, b, (rule[0], rule[1], 0))
    out["conservative"] = correct(previous, vf, a, b, (rule[0] * 0.1, 1, rule[2]))
    out["mean"] = correct(previous, vf, (a + b) * 0.5, (a + b) * 0.5, rule)
    return out
