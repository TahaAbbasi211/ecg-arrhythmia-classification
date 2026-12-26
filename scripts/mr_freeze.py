"""Pick pure two-direction rules on held-out training probabilities."""

import json
from itertools import product
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from scripts.verify_assets import digest
from src.replay_metric import evidence, eligible, MODES
from src.research import REPORT, RUN, save


def search(p, y, g, ev, source):
    target = 5 - source
    use = (p == source) & (ev[:, 0] >= 0.45)
    a = ev[use, :5].copy()
    a[:, 3:] = np.minimum(a[:, 3:], ev[use, 5:7])
    if source == 2:
        grid = (
            [0.7, 0.8, 0.9, 0.95],
            [0.6, 0.75, 0.85, 0.9, 0.95],
            [0.95, 0.97, 0.98, 0.99],
            [0.025, 0.05, 0.10, 0.15],
            [0.6, 0.7, 0.8],
        )
    else:
        grid = (
            [0.75, 0.8, 0.85, 0.9, 0.925, 0.95],
            [0.5, 0.7, 0.8, 0.9, 0.95],
            [0.8, 0.85, 0.9, 0.95],
            [-2.0],
            [0.45],
        )
    options = []
    for rule in product(*grid):
        ids = eligible(a, rule)
        if not ids.any() or (y[use][ids] != target).any():
            continue
        patients, n = np.unique(g[use][ids], return_counts=True)
        n = n.clip(max=3)
        options.append((len(n), int(n.sum() - n.max()), int(n.sum()), rule, patients))
    if not options:
        raise ValueError("No pure point")
    best = max(options, key=lambda item: item[:4])
    print("target", target, "pure", len(options), best)
    return best[3], dict(pure=len(options), patients=best[-1], hits=best[2], outside_largest=best[1])


def main():
    data = dict(np.load(RUN / "ha-cache.npz"))
    a, p, y, g = [data[k] for k in ("a", "p", "y", "patient")]
    encoded = []
    info = {}
    for mode in MODES:
        meta = json.loads((RUN / f"mr-{mode}.json").read_text())
        info[mode] = meta
        if mode in MODES[:2]:
            with np.load(RUN / f"mr-{mode}-oof.npz") as file:
                encoded.append((file["z"], file["prob"]))
    ev = np.empty((len(a), 7))
    for k in np.unique(g):
        m = g == k
        ev[m] = evidence(a[m], p[m], [(z[m], s[m]) for z, s in encoded])
    rules, selection = {}, {}
    for c, route in ((2, "to_F"), (3, "to_V")):
        rules[route], selection[route] = search(p, y, g, ev, c)
    fv = np.isin(y, [2, 3])
    rank = np.mean([s[:, 2] / s[:, 1:].sum(1) for _, s in encoded], axis=0)
    ap = average_precision_score(y[fv] == 3, rank[fv])
    print("paired", ap)
    save(
        REPORT / "mr-frozen.json",
        dict(
            parent=digest(REPORT / "ha-frozen.json"),
            models=info,
            ap=ap,
            rules=rules,
            selection=selection,
            cap=3,
            counts=np.bincount(y, minlength=6),
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
