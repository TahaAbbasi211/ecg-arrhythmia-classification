"""Remove all SVDB patients from attention fitting and repeat the fixed policy."""

from pathlib import Path
import numpy as np
from scripts.gat_train import SEEDS, collect, train
from scripts.gat_report import record, settings
from scripts.svc_report import summarize, TOLERANCES
from scripts.tg_cache import split
from scripts.verify_assets import digest
from src.research import REPORT, RUN, save


def evaluate(models, items):
    data = {}
    for item in items:
        d, k, out = record(item, models)
        data[k] = out
    result = {}
    for t in TOLERANCES:
        rows = {k: row[t] for k, row in data.items()}
        result[t] = dict(
            **summarize(rows, "full"), changes={k: r["full"] for k, r in rows.items() if r["full"].any()}
        )
    return result


if __name__ == "__main__":
    settings()
    data = collect("fit")
    keep = ~np.char.startswith(data[2], "svdb-")
    training = [v[keep] for v in data]
    subjects = sorted(set(training[2].tolist()))
    print(len(subjects), len(training[1]), np.bincount(training[1]), flush=True)
    models = {}
    for flag, name in enumerate(("standard", "regularized")):
        models[name] = [train(training, seed, bool(flag)) for seed in SEEDS]
        print(name, flush=True)
    save(RUN / "gat-transfer-models.json", models)
    parts = split()
    groups = {
        key: [r for r in items if r[0] == "svdb"]
        for key, items in parts.items()
        if key in ("fit", "target", "test", "calibrate")
    }
    groups["all"] = sum(groups.values(), [])
    result = {name: evaluate(models, items) for name, items in groups.items()}
    for name, r in result.items():
        print(name, r["36"]["moves"], r["36"]["helped"], flush=True)
    paths = [
        Path("scripts/gat_transfer.py"),
        Path("src/gat_guard.py"),
        REPORT / "gat-frozen.json",
        Path("scripts/gat_report.py"),
    ]
    save(
        REPORT / "gat-transfer.json",
        dict(
            train_subjects=subjects,
            candidates=int(keep.sum()),
            groups=result,
            sources={p.as_posix(): digest(p) for p in paths},
        ),
    )
