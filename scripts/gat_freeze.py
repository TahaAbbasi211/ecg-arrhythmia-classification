"""Lock GAT weights, decision logic, and patient splits before evaluation."""

import json
from pathlib import Path
from scripts.gat_train import SEEDS, collect
from scripts.tg_cache import split
from scripts.verify_assets import digest
from src.gat_gate import ensembles, boundary
from src.percentile_gat import COLUMNS
from src.research import REPORT, RUN, save


def protocol():
    inputs = [
        Path("src/percentile_gat.py"),
        Path("src/gat_gate.py"),
        Path("scripts/gat_train.py"),
        Path("scripts/gat_freeze.py"),
        REPORT / "tg-summary.json",
        REPORT / "tg-frozen.json",
        REPORT / "tg-records.json",
    ]
    return dict(
        sources={p.as_posix(): digest(p) for p in inputs},
        fields=list(COLUMNS),
        seeds=list(SEEDS),
        groups={name: [list(r) for r in rows] for name, rows in split().items()},
        development=["fit", "calibrate", "target"],
        comparator="tg full",
        tolerance=[36, 54],
        constraint="Zero incorrect changes in each window",
    )


if __name__ == "__main__":
    models = {}
    for name, file in (("standard", "gat-models.json"), ("regularized", "gat-reg-models.json")):
        family = json.loads((RUN / file).read_text())
        if [m["seed"] for m in family] != list(SEEDS) or any(
            m.setdefault("regularized", False) != (name == "regularized") for m in family
        ):
            raise ValueError("Unexpected model family")
        models[name] = family
    cfg = protocol()
    limit = 1.0
    development = {}
    for name in cfg["development"]:
        x, y, u, _, _ = collect(name)
        score, ok = boundary(x, ensembles(x, models))
        a = ok & (score > limit)
        if (y[a] != 1).any():
            raise ValueError("Unsafe development correction")
        development[name] = dict(
            candidates=len(y), subjects=len(set(u)), correct=int(a.sum()), helped=len(set(u[a]))
        )
        print(name, development[name], flush=True)
    save(
        REPORT / "gat-frozen.json",
        dict(protocol=cfg, models=models, limit=limit, development=development),
    )
