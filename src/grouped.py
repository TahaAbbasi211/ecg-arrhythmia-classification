"""Outer patients never enter inner training, scaling or operating point selection."""

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from src.research import CFG, fit
from scripts.train_v3 import tune_weights_nsv


def folds(y, g, n):
    cv = StratifiedGroupKFold(n, shuffle=True, random_state=CFG["seed"])
    for train, test in cv.split(np.zeros(len(y)), y, g):
        if set(g[train]) & set(g[test]):
            raise ValueError("Patient leakage")
        yield train, test


def nested(x, y, g):
    outer = np.zeros((len(y), 3))
    selected = np.zeros(len(y), int)
    audit = []
    for train, val in folds(y, g, CFG["folds"]):
        inner = np.zeros((len(train), 3))
        for a, b in folds(y[train], g[train], 3):
            inner[b] = fit(x[train[a]], y[train[a]]).predict_proba(x[train[b]])
        weights, _ = tune_weights_nsv(inner, y[train])
        outer[val] = fit(x[train], y[train]).predict_proba(x[val])
        selected[val] = (outer[val] * weights[:3]).argmax(1)
        audit.append(dict(validation=np.unique(g[val]), weights=weights))
        print(audit[-1], flush=True)
    return outer, selected, audit
