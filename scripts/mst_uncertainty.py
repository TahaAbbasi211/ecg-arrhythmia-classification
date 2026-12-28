"""Paired patient bootstrap of confidence losses from the saved 100 ms counts."""

import json
from pathlib import Path
import numpy as np
from scripts.dig_cache import parts, MANIFESTS
from scripts.dro_report import read
from scripts.mst_report import extra_tasks, patient
from scripts.tg_ltstdb import FILE, DB
from scripts.verify_assets import digest
from src.research import REPORT, save

SEED = 61
DRAWS = 10000


def compare(archive, items, links):
    pooled = {}
    for d, k in items:
        r = archive[d][k]["36"]
        if r["candidates"]:
            total = pooled.setdefault(patient(d, k, links), np.zeros(5))
            total += [r["candidates"], *r["loss"]]
    data = np.stack([pooled[k] for k in sorted(pooled)])
    loss = data[:, 1:] / data[:, :1]
    delta = loss[:, 1::2] - loss[:, ::2]
    rng = np.random.default_rng(SEED)
    sample = rng.integers(len(data), size=(DRAWS, len(data)))
    bounds = np.quantile(delta[sample].mean(axis=1), [0.025, 0.975], axis=0)
    return dict(
        patients=len(data),
        **{
            k: dict(
                delta=float(delta[:, i].mean()),
                interval=bounds[:, i].tolist(),
                improved=int((delta[:, i] < 0).sum()),
            )
            for i, k in enumerate(("nll", "brier"))
        },
    )


def evaluate(archive):
    links = read("svc-summary")["links"]
    links[DB] = {k: v["patient"] for k, v in json.loads(FILE.read_text()).items()}
    p = parts()
    lt = sum([p[d] for d in MANIFESTS], [])
    items = dict(
        independent=p["test"] + p["long"] + p["nsr"] + lt,
        ltstdb_all=lt,
        additional=extra_tasks(),
        unseen_windows=lt + p["nsr"] + extra_tasks(),
    )
    return {name: compare(archive, rows, links) for name, rows in items.items()}


if __name__ == "__main__":
    sources = [
        REPORT / "mst-records.json",
        REPORT / "mst-summary.json",
        Path("scripts/mst_uncertainty.py"),
    ]
    save(
        REPORT / "mst-uncertainty.json",
        dict(
            seed=SEED,
            draws=DRAWS,
            groups=evaluate(read("mst-records")),
            sources={path.as_posix(): digest(path) for path in sources},
        ),
    )
