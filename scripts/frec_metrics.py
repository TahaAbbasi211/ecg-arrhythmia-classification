"""Full-event comparisons for a frozen N-to-F recovery rule."""

import numpy as np
from scripts.vft_metrics import summary
from scripts.r_report import interval
from src.research import CFG


def update(before, switches):
    if before.shape[-2:] != (6, 7) or switches.shape != before.shape[:-1]:
        raise ValueError("Invalid event matrix")
    if (switches < 0).any() or (switches > before[..., 0]).any() or switches[..., 4].any():
        raise ValueError("Invalid previous N counts")
    after = before.copy()
    after[..., 0] -= switches
    after[..., 3] += switches
    np.testing.assert_array_equal(before.sum(-1), after.sum(-1))
    np.testing.assert_array_equal(before[..., [1, 2, 4, 5, 6]], after[..., [1, 2, 4, 5, 6]])
    return after


def measure(before, switches):
    after = update(before, switches)
    a, b = summary(before), summary(after)
    if a["S"] != b["S"] or a["V"] != b["V"]:
        raise ValueError("S or V changed")
    return dict(
        N=b["N"],
        F=b["F"],
        by_truth=switches,
        recovered=int(switches[3]),
        lost_N=int(switches[0]),
        extra_false_F=int(switches.sum() - switches[3]),
    )


def paired(before, switches):
    after = update(before, switches)
    idx = np.random.default_rng(CFG["seed"]).integers(len(before), size=(CFG["bootstrap"], len(before)))
    a, b = before[idx].sum(1), after[idx].sum(1)
    result = {}
    for i, k in ((0, "N"), (3, "F")):

        def measures(cm):
            tp = cm[:, i, i]
            support = cm[:, i].sum(1)
            pred = cm[:, :, i].sum(1)

            def divide(x, y):
                return np.divide(x, y, out=np.full(len(y), np.nan), where=(support > 0) & (y > 0))

            return dict(
                recall=divide(tp, support), precision=divide(tp, pred), f1=divide(2 * tp, pred + support)
            )

        old, new = measures(a), measures(b)
        result[k] = {metric: interval(new[metric] - old[metric]) for metric in old}
    return result
