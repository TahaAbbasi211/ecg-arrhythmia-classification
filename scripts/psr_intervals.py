"""Patient-paired uncertainty for S precision with variable prediction counts."""

import numpy as np
from scripts.dro_report import read
from src.research import REPORT, save


def precision(rows, t, draws=10000):
    pairs = []
    for r in rows.values():
        old, new = [np.asarray(r[t][s]["cm"])[:, 1] for s in ("previous", "adaptive")]
        pairs.append((old[1], old.sum(), new[1], new.sum()))
    ix = np.random.default_rng(42).integers(len(rows), size=(draws, len(rows)))
    a, b, c, d = np.asarray(pairs)[ix].sum(axis=1).T
    valid = (b > 0) & (d > 0)
    diff = c[valid] / d[valid] - a[valid] / b[valid]
    return dict(
        valid=int(valid.sum()),
        draws=draws,
        interval=np.percentile(diff, [2.5, 97.5]) if len(diff) else None,
    )


def calculate():
    records = read("psr-results")["records"]
    records["without_target"] = {k: r for k, r in records["development"].items() if k != "p03956"}
    records["challenge"] = read("psr-challenge")["records"]
    return {name: {t: precision(rows, t) for t in ("36", "54")} for name, rows in records.items()}


if __name__ == "__main__":
    save(REPORT / "psr-intervals.json", calculate())
