"""Equal-child path attribution to a single raw class logit."""

import numpy as np


def explain(model, row, c):
    values = np.zeros(len(row))
    base = model["baseline"][c]
    for trees in model["iterations"]:
        tree = trees[c]
        left, right = tree["left"], tree["right"]
        expected = tree["value"].copy()
        for i in reversed(range(len(left))):
            if left[i] != -1:
                expected[i] = (expected[left[i]] + expected[right[i]]) / 2
        base += expected[0]
        i = 0
        while left[i] != -1:
            f = tree["feature"][i]
            child = left[i] if row[f] <= tree["threshold"][i] else right[i]
            values[f] += expected[child] - expected[i]
            i = child
    return base, values
