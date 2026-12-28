"""Lock training assets and thresholds using only the three development partitions."""

import json
from pathlib import Path
from scripts.dig_train import SEEDS, MODES, collect
from scripts.tg_cache import split
from scripts.verify_assets import digest
from src.domain_graph import FIELDS, scores
from src.domain_gate import eligibility
from src.research import REPORT, RUN, save


def protocol():
    inputs = [
        REPORT / "gat-frozen.json",
        REPORT / "gat-records.json",
        REPORT / "gat-summary.json",
        Path("src/gat_guard.py"),
        Path("src/domain_graph.py"),
        Path("src/domain_gate.py"),
        Path("scripts/dig_cache.py"),
        Path("scripts/dig_train.py"),
        Path("scripts/dig_freeze.py"),
        Path("scripts/svc_train.py"),
    ]
    return dict(
        sources={p.as_posix(): digest(p) for p in inputs},
        fields=list(FIELDS),
        seeds=list(SEEDS),
        modes=list(MODES),
        development=["fit", "calibrate", "target"],
        groups={name: [list(r) for r in rows] for name, rows in split().items()},
        comparator="gat full",
        tolerance=[36, 54],
    )


if __name__ == "__main__":
    cfg = protocol()
    models = {}
    for mode in MODES:
        family = json.loads((RUN / f"dig-{mode}.json").read_text())
        if [(m["seed"], m["mode"]) for m in family] != [(s, mode) for s in SEEDS]:
            raise ValueError("Unexpected ensemble")
        models[mode] = family
    development = {}
    limit = 0.0
    for name in cfg["development"]:
        x, y, u, _, _ = collect(split()[name])
        active = eligibility(x) & (scores(x, models["full"])[2] > limit)
        if (y[active] != 1).any():
            raise ValueError("Incorrect development decision")
        development[name] = dict(
            candidates=len(y),
            subjects=len(set(u)),
            correct=int(active.sum()),
            helped=len(set(u[active])),
        )
        print(name, development[name], flush=True)
    save(
        REPORT / "dig-frozen.json",
        dict(protocol=cfg, models=models, development=development, limit=limit),
    )
