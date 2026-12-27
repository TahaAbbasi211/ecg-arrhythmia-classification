"""Freeze a high-specificity operating point and an independent five-beat review budget."""

import json
from itertools import product
import numpy as np
from sklearn.metrics import average_precision_score
from scripts.verify_assets import digest
from src.mt_policy import MODES, NAMES, scores, eligible, BUDGET
from src.research import REPORT, RUN, save


def search(z, s, y, g):
    use = (s >= 0.55) & (y != 4)
    z, s, y, g = z[use], s[use], y[use], g[use]
    options = []
    for rule in product(
        (0.55, 0.65, 0.75, 0.80, 0.85, 0.90),
        (-1, 0.05, 0.15, 0.25),
        (0.55, 0.75, 0.95, 2),
        (0.2, 0.35, 0.5, 0.75, 2),
    ):
        ids = eligible(z, s, rule)
        if not ids.any() or not (y[ids] == 3).all():
            continue
        who, n = np.unique(g[ids], return_counts=True)
        if len(who) < 2 or len(set(who) - {"mitdb-208"}) < 2:
            continue
        n = n.clip(max=2)
        options.append((len(who), int(n.sum() - n.max()), int(n.sum()), rule, who))
    if not options:
        return dict(rule=[1.01, -1, 2, 2], pure=0, patients=[], hits=0)
    best = max(options, key=lambda item: item[:4])
    return dict(rule=best[3], pure=len(options), patients=best[-1], hits=best[2])


def main():
    data = dict(np.load(RUN / "mt-development.npz"))
    g, y, z = data["patients"], data["y"], data["values"][:, -10:]
    s = scores(np.column_stack([np.load(RUN / f"mt-{k}.npy") for k in MODES]))
    cfg = search(z, s[:, 0], y, g)
    print(cfg)
    model = {k: json.loads((RUN / f"mt-{k}.json").read_text()) for k in MODES}
    results = {}
    for name, confidence in zip(NAMES, s.T, strict=True):
        use = y != 4
        no208 = use & (g != "mitdb-208")
        hits = {}
        for k in np.unique(g):
            ids = np.flatnonzero(g == k)
            top = ids[np.argsort(-confidence[ids], kind="stable")[:BUDGET]]
            hits[str(k)] = int((y[top] == 3).sum())
        results[name] = dict(
            ap=average_precision_score(y[use] == 3, confidence[use]),
            ap_without_208=average_precision_score(y[no208] == 3, confidence[no208]),
            hits=hits,
        )
        print(
            name,
            round(results[name]["ap"], 4),
            round(results[name]["ap_without_208"], 4),
            sum(hits.values()),
            sum(v > 0 for v in hits.values()),
        )
    save(
        REPORT / "mt-frozen.json",
        dict(
            cfg,
            models=model,
            parent=digest(REPORT / "mr-summary.json"),
            primary="mixed",
            budget=BUDGET,
            cap=2,
            development=results,
        ),
    )


if __name__ == "__main__":
    main()
