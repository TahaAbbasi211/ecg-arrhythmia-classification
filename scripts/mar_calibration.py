"""Patient-weighted reliability and paired uncertainty for SVDB and LTSTDB."""

from pathlib import Path
import numpy as np
from scipy.special import expit
from scripts.cpr_cache import cohorts
from scripts.dro_report import read
from scripts.mar_freeze import collect
from scripts.verify_assets import digest
from src.mar import design
from src.research import REPORT, save

SEED = 37
DRAWS = 10000


def summarize(rows):
    a = np.stack(list(rows.values()))
    totals = a.sum(0)
    count = totals[0].sum()
    return dict(
        ece=float(np.abs(totals[1] - totals[2]).sum() / count),
        gap=float((totals[1] - totals[2]).sum() / count),
    )


def evaluate(y, u, values):
    ids = np.unique(u)
    samples = np.random.default_rng(SEED).integers(len(ids), size=(DRAWS, len(ids)))
    result = {}
    for name, p in values.items():
        by_patient = {}
        losses = []
        for person in ids:
            use = u == person
            q = p[use]
            target = y[use] == 1
            bins = np.minimum((q * 10).astype(int), 9)
            # Equal mass per patient, even with multiple recording intervals.
            counts = np.stack(
                [np.bincount(bins, weights=w, minlength=10) for w in (None, q, target.astype(float))]
            ) / len(q)
            by_patient[str(person)] = counts
            losses.append(
                [
                    -np.log(np.clip(np.where(target, q, 1 - q), 1e-15, 1)).mean(),
                    np.square(q - target).mean(),
                ]
            )
        a = np.array(losses)
        if name == "previous":
            baseline = a
        delta = a - baseline
        interval = np.quantile(delta[samples].mean(1), [0.025, 0.975], axis=0)
        result[name] = dict(
            **summarize(by_patient),
            bins=np.mean(list(by_patient.values()), axis=0),
            nll=float(a[:, 0].mean()),
            brier=float(a[:, 1].mean()),
            improved=(delta < 0).sum(0),
            nll_interval=interval[:, 0],
            brier_interval=interval[:, 1],
        )
    return dict(patients=ids.tolist(), candidates=len(y), scores=result)


def run():
    parts = cohorts()
    model = read("mar-frozen")["models"]
    out = {}
    for name, items in dict(
        svdb_test=[r for r in parts["test"] if r[0] == "svdb"],
        ltstdb_all=sum([v for k, v in parts.items() if k.startswith("ltstdb")], []),
    ).items():
        x, p, old, retr, h, m, y, u = collect(items)
        scores = dict(previous=old, transformer=p, retrieval=retr)
        for key, b in model.items():
            scores[key] = expit(design(p, retr, m, key) @ b["weights"])
        out[name] = evaluate(y, u, scores)
    return out


if __name__ == "__main__":
    files = [Path("scripts/mar_calibration.py"), REPORT / "mar-frozen.json", REPORT / "mar-summary.json"]
    save(
        REPORT / "mar-calibration.json",
        dict(
            groups=run(),
            seed=SEED,
            draws=DRAWS,
            sources={path.as_posix(): digest(path) for path in files},
        ),
    )
