"""Patient-fold sensitivity of the last stage, with frozen upstream development timelines."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.regime_train import train, calibration, examples
from scripts.verify_assets import digest
from src.regime import evidence
from src.research import REPORT, save


def sources():
    files = [
        Path("scripts/regime_stress.py"),
        Path("scripts/regime_train.py"),
        Path("src/regime.py"),
        REPORT / "regime-frozen.json",
    ]
    return {p.as_posix(): digest(p) for p in files}


def folds(rows):
    keys = sorted(rows)
    for j in range(5):
        test = keys[j::5]
        development = {k: rows[k] for k in keys if k not in test}
        fit = [k for i, k in enumerate(development) if i % 4]
        model = train(development, fit)
        cfg = calibration(development, model)
        counts = {}
        for k in test:
            d = rows[k]
            score = evidence(d, model)
            cuts = cfg["limits"][d["route"]]
            masks = dict(
                adaptive=score + d["shift"] > cuts,
                static=score > cuts,
                conservative=score + d["shift"] > cuts + 0.05,
                strict=score + d["shift"] > cfg["strict"][d["route"]],
            )
            counts[k] = {
                name: [np.bincount(y[mask & d["eligible"]], minlength=6) for y in d["truth"]]
                for name, mask in masks.items()
            }
        yield dict(
            fit=fit,
            threshold_patients=list(development),
            limits=cfg["limits"],
            strict=cfg["strict"],
            test=counts,
        )


if __name__ == "__main__":
    rows = dict(examples(read("hvr-frozen")))
    result = list(folds(rows))
    save(REPORT / "regime-stress.json", dict(sources=sources(), folds=result))
