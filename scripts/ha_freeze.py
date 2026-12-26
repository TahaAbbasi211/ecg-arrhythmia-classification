"""Choose thresholds using grouped development scores only."""

from itertools import product
import json
import numpy as np
from src.domain_review import qualifies
from src.research import REPORT, RUN, save
from scripts.verify_assets import digest


def search(c, a, p, s, y, groups):
    if c == "veto":
        grid = (
            [0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
            [0.6, 0.75, 0.9, 1],
            [0.8, 0.9, 0.95, 0.98],
            [0.5, 0.7, 0.85, 0.95, 1.1],
        )
        # A CP singleton needs sqrt(temporal * min_rank) > q and temporal <= 1.
        q = json.loads((REPORT / "cp-frozen.json").read_text())["rules"]["primary"]["q"]
        mask = (p == 3) & (a[:, :2].min(1) > q**2)
    else:
        grid = (
            [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            [0.1, 0.25, 0.5, 0.7, 0.8, 0.9],
            [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98],
            [0.6, 0.8, 0.9, 1.1],
        )
        mask = (p == 2 if c == "ventricular" else np.isin(p, [3, 4, 6])) & (s >= 0.05)
    y, g = y[mask], groups[mask]
    s, r, v, f = s[mask], a[mask, :2].min(1), a[mask, 23], a[mask, 27]
    options = []
    for rule in product(*grid):
        ids = qualifies(c, s, r, v, f, rule)
        if not ids.any():
            continue
        if c == "veto":
            if (y[ids] == 3).any():
                continue
            ids &= y == 2
        elif (y[ids] != 3).any():
            continue
        if not ids.any():
            continue
        keys, counts = np.unique(g[ids], return_counts=True)
        counts = counts.clip(max=3)
        low, rank, shape, ceiling = rule
        options.append(
            (
                len(keys),
                int(counts.sum() - counts.max()),
                int(counts.sum()),
                -low if c == "veto" else low,
                shape,
                -ceiling,
                rule,
            )
        )
    if not options:
        raise ValueError("No pure rule")
    best = max(options)
    print(c, best, flush=True)
    return best[-1], dict(
        pure=len(options), beneficiaries=best[0], outside_largest=best[1], hits=best[2]
    )


def main():
    cfg = json.loads((RUN / "ha-training.json").read_text())
    model = RUN / "ha-models.json"
    if digest(model) != cfg["models"]:
        raise ValueError("Expert checkpoint changed")
    with np.load(RUN / "ha-cache.npz") as data:
        a, p, y, g = [data[k] for k in ("a", "p", "y", "patient")]
    scores = np.load(RUN / "ha-full.npy")
    rules, selection = {}, {}
    for c in ("veto", "ventricular", "rescue"):
        rules[c], selection[c] = search(c, a, p, scores, y, g)
    (REPORT / "ha-models.json").write_bytes(model.read_bytes())
    save(REPORT / "ha-frozen.json", dict(cfg, rules=rules, selection=selection, floor=0.05, cap=3))


if __name__ == "__main__":
    main()
