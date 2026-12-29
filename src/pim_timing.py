"""Abstain on borderline S prematurity without spending the leftover quota."""

import numpy as np
from src.mvr import FIELDS
from src.mvr_policy import merge
from src.pim_policy import evaluate


def guarded(a, cfg):
    grids, prob = evaluate(a, cfg)
    old = dict(zip(*grids["refined"], strict=True))
    current = dict(zip(*grids["adaptive"], strict=True))
    # Rebuild from the complete rescue set. Earlier accepted S calls stay fixed.
    s = np.array(
        [
            current.get(q) == 1 and (old.get(q) == 1 or pre < 0.75)
            for q, pre in zip(a["q"], a["x"][:, FIELDS.index("pre")], strict=True)
        ],
        bool,
    )
    v = np.array([current.get(q) == 2 for q in a["q"]], bool)
    return dict(refined=grids["refined"], initial=grids["adaptive"], adaptive=merge(a, s, v)), prob
