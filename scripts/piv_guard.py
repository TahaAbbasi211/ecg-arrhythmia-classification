"""Refit the order statistic on the same risk patients for the revised rule."""

import numpy as np
from scipy.special import expit
from scripts.dro_report import read
from scripts.piv_train import collect, transform, protocol
from src.piv import cutoff, eligible
from src.piv_guard import consensus, priority
from src.research import REPORT, save


def thresholds(cfg):
    if cfg["protocol"] != protocol():
        raise ValueError("Changed inputs")
    results = {}
    for key, plan in cfg["protocol"]["plans"].items():
        data = collect(plan["risk"])
        if data is None:
            results[key] = dict(limit=1.0, maxima={})
            continue
        x, prev, m, v, y, u = data
        a, h = transform(data, cfg["metrics"]["full"], "full")
        q = expit(a @ cfg["heads"]["full"]["domains"][key]["weights"])
        r = eligible(x, m, v, h, q, "full")
        updated = consensus(x, m, q, r, h, v)
        results[key] = cutoff(plan["risk"], u, y, priority(q, m), updated)
        print(key, results[key]["limit"], np.bincount(y[updated > 0], minlength=3))
    return results


if __name__ == "__main__":
    save(REPORT / "piv-guard.json", thresholds(read("piv-frozen")))
