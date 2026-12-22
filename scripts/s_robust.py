"""Exploratory DS1 robustness screen. No holdout data enter this search."""

from itertools import product
import numpy as np
from scripts.s_select import counts, qualifies, summary
from scripts.s_study import development_data
from src.s_specialist import bounded
from src.research import REPORT, RUN, save


def screen(predictions, y, missed):
    def measure(rows, setting):
        return summary(counts(y, bounded(rows, setting), missed))

    baseline = {k: measure(rows, None) for k, rows in predictions.items()}
    # A nonzero lower bound requires some HGB support for every new S call.
    grid = [
        [0.01, 0.025, 0.05, 0.1, 0.2, 0.3],
        [0.6, 0.7, 0.8, 0.85, 0.9, 0.95],
        [0.35, 0.40, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8],
    ]
    choices = []
    for setting in product(*grid):
        candidate = {k: measure(rows, setting) for k, rows in predictions.items()}
        if all(qualifies(baseline[k], r) for k, r in candidate.items()):
            worst = min(v["full"]["S_f1"] for v in candidate.values())
            choices.append(dict(setting=setting, worst=worst, results=candidate))
    ranked = sorted(choices, key=lambda item: item["worst"], reverse=True)
    return dict(
        reference=baseline, grid=grid, eligible=len(choices), winner=ranked[0] if ranked else None
    )


if __name__ == "__main__":
    data = development_data()
    predictions = {str(k): np.load(RUN / f"s-lopo-{k}.npy") for k in (65, 100)}
    with np.load(RUN / "s-outer.npz") as archive:
        predictions["four_fold"] = archive["pred"]
    report = screen(predictions, data["dy"], data["missed"].sum(0))
    save(REPORT / "s-robust.json", report)
    print(report["eligible"], report["winner"])
