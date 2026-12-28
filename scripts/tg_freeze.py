"""Freeze the ensemble and thresholds using only development and the named case."""

import json
from pathlib import Path
import numpy as np
from scripts.tg_cache import split
from scripts.tg_train import MODES, SEEDS, collect
from scripts.verify_assets import digest
from src.beat_graph import FIELDS
from src.graph_scores import masks, scores, select
from src.research import REPORT, RUN, save


def protocol():
    inputs = [
        REPORT / "pt-summary.json",
        REPORT / "pt-records.json",
        Path("src/pt_timing.py"),
        Path("src/sv_clusters.py"),
        Path("src/beat_graph.py"),
        Path("src/graph_scores.py"),
        Path("scripts/tg_train.py"),
        Path("scripts/tg_cache.py"),
        Path("scripts/tg_freeze.py"),
    ]
    return dict(
        sources={p.as_posix(): digest(p) for p in inputs},
        fields=list(FIELDS),
        groups={name: [list(r) for r in rows] for name, rows in split().items()},
        seeds=list(SEEDS),
        development=["fit", "calibrate", "target"],
        evaluation=["test", "long", "nsr"],
        comparator="pt full",
        tolerance=[36, 54],
        constraint="Zero incorrect changes in each window",
    )


def calibrate(data, models):
    batches = []
    for group, (x, y, *_) in data.items():
        values = scores(x, models)
        eligible, close = masks(x)
        batches.append((group, x, y, eligible, close, values))
    limits = {}
    for mode in (*MODES, "full"):
        short, high = 0.4, 2.5
        for _, _, y, eligible, close, values in batches:
            score = values[mode]
            strong = np.minimum(score, values["graph"]) if mode == "full" else score
            bad = eligible & (y != 1)
            short = max(short, float(score[bad & close].max(initial=-np.inf)) + 0.15)
            high = max(high, float(strong[bad].max(initial=-np.inf)) + 0.25)
        limits[mode] = [short, high]
    results = {}
    for group, x, y, _, _, values in batches:
        results[group] = {}
        for mode in limits:
            take = select(x, values, limits, mode)
            if np.any(y[take] != 1):
                raise ValueError("Unsafe threshold")
            results[group][mode] = int(take.sum())
    return limits, results


if __name__ == "__main__":
    cfg = protocol()
    models = {m: json.loads((RUN / f"tg-{m}.json").read_text()) for m in MODES}
    limits, results = calibrate({s: collect(s) for s in cfg["development"]}, models)
    print(limits, results)
    save(REPORT / "tg-frozen.json", dict(protocol=cfg, models=models, limits=limits, results=results))
