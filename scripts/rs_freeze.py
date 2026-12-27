"""Fit patient-level review budgets on development N proxies only."""

import json
from pathlib import Path
from itertools import product
import numpy as np
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.research import REPORT, RUN, save
from src.residual_policy import COLUMNS, rankings, top


def tune(score, mask, y, g, limit):
    keys = np.unique(g)
    ids = np.stack([top(np.where(mask & (g == k), 0, 1), score, 3) for k in keys])
    values = score[ids].astype(float)
    ref = y[ids] == 3
    outside = keys != "mitdb-208"
    options = []
    for floor, fraction in product(np.arange(20) * 0.05, (0, 0.5, 0.7, 0.85, 0.95)):
        selected = values >= np.maximum(floor, values[:, 0:1] * fraction)
        cost = int(selected.sum())
        if cost > limit * len(keys):
            continue
        hits = (selected & ref).sum(1)
        options.append(
            (
                (
                    int((hits > 0).sum()),
                    int(hits[outside].sum()),
                    int(hits.sum()),
                    -cost,
                    floor,
                    fraction,
                ),
                hits,
            )
        )
    best, hits = max(options, key=lambda pair: pair[0])
    auto = 1.01
    for t in (0.99, 0.975, 0.95, 0.925, 0.9, 0.85, 0.8, 0.75, 0.7):
        chosen = values[:, 0] >= t
        if chosen[outside].sum() >= 2 and ref[chosen, 0].all():
            auto = t
    return dict(
        rule=list(best[-2:]),
        patients=best[0],
        outside208=best[1],
        hits=best[2],
        cost=-best[3],
        auto=auto,
        fixed_hits=int(ref.sum()),
        fixed_patients=int(ref.any(1).sum()),
    )


def main():
    data = dict(np.load(RUN / "mt-development.npz"))
    g, y = data["patients"], data["y"]
    oof = dict(np.load(RUN / "rs-oof.npz"))
    s = rankings(np.column_stack([oof[k] for k in COLUMNS]))
    normal = oof["normal"]
    dev = {name: tune(v, normal, y, g, 2) for name, v in s.items()}
    compact = tune(s["combined"], normal, y, g, 1)
    for k, v in dict(dev, compact=compact).items():
        print(k, v)
    save(
        REPORT / "rs-frozen.json",
        dict(
            models=json.loads((RUN / "rs-models.json").read_text()),
            primary="ensemble",
            controls=digest(Path("configs/residual-ltafdb.json")),
            parent=digest(REPORT / "mt-frozen.json"),
            prior=digest(REPORT / "mt-summary.json"),
            patients=read("tcp-frozen")["folds"],
            eligible=int(normal.sum()),
            hidden=int((normal & (y == 3)).sum()),
            positive=len(set(g[normal & (y == 3)])),
            rules={k: v["rule"] for k, v in dev.items()},
            compact=compact["rule"],
            auto=dev["combined"]["auto"],
            development=dict(dev, compact=compact),
        ),
    )


if __name__ == "__main__":
    main()
