"""Routing for a pair of contrastive models. Only V and F are eligible."""

import numpy as np
from src.vft_decision import revise


def decisions(vf, scores, rule):
    predicted = {name: revise(vf, p, rule) for name, p in scores.items()}
    base = vf.argmax(1)
    first, second = predicted["full"], predicted["replicate"]
    agreed = np.where(first == second, first, base)
    predicted["agreement"] = agreed
    predicted["v_only"] = np.where(base == 3, agreed, base)
    predicted["cautious"] = np.where(
        base == 3,
        revise(vf, np.maximum(scores["full"], scores["replicate"]), (min(rule[0], 0.005), 1, rule[2])),
        base,
    )
    for result in predicted.values():
        changed = base != result
        if not (np.isin(base[changed], [2, 3]) & np.isin(result[changed], [2, 3])).all():
            raise ValueError("Invalid change outside V/F")
    return predicted
