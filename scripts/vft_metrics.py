"""Full classified-event counts, including missed references, extras and rejected X calls."""

import numpy as np
from src.metrics import ratio


def matrix(y, pred, missed):
    if len(pred) != len(y) or not np.isin(y, range(6)).all() or not np.isin(pred, range(5)).all():
        raise ValueError("Unexpected classes")
    cm = np.bincount(y * 6 + pred, minlength=36).reshape(6, 6)
    cm[4] = 0  # Q references participate in alignment only
    cm[:4, 5] = missed
    return cm


def summary(cm):
    result = {}
    for i, k in enumerate("NSVF"):
        tp = cm[i, i]
        support = cm[i].sum()
        calls = cm[:, i].sum()
        result[k] = dict(
            precision=ratio(tp, calls),
            recall=ratio(tp, support),
            f1=ratio(2 * tp, calls + support),
            support=int(support),
            predicted=int(calls),
        )
    result.update(V_to_F=int(cm[2, 3]), F_to_V=int(cm[3, 2]), confusions=int(cm[2, 3] + cm[3, 2]))
    return result


def verify(before, after):
    np.testing.assert_array_equal(before.sum(-1), after.sum(-1))
    np.testing.assert_array_equal(before[..., [0, 1, 4, 5]], after[..., [0, 1, 4, 5]])
    if (after < 0).any():
        raise ValueError("Negative event counts")


def comparison(before, after):
    verify(before, after)
    a, b = summary(before), summary(after)
    return dict(
        **b,
        delta=b["confusions"] - a["confusions"],
        V_to_F_delta=b["V_to_F"] - a["V_to_F"],
        F_to_V_delta=b["F_to_V"] - a["F_to_V"],
    )
