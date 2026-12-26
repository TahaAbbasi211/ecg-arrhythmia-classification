"""Cache label-free ranker outputs for later calibration windows."""

import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.al_study import ROOT, OUT, load, rank, RANKERS, SOURCES
from scripts.dro_data import sha
from scripts.verify_assets import digest
from src.research import RUN, save

CACHE = ROOT / "bayes"


def prepare(db):
    cfg, models = load()
    if digest(ROOT / db / "index.json") != cfg["cohorts"][db]:
        raise ValueError("Changed cohort")
    oof = None
    if db == "development":
        oof = np.column_stack([np.load(RUN / f"al-{k}.npy") for k in RANKERS])
    dest = CACHE / db
    dest.mkdir(parents=True, exist_ok=True)
    index = []
    for meta in json.loads((ROOT / db / "index.json").read_text()):
        path = OUT / db / meta["file"]
        if sha(path) != meta["sha256"]:
            raise ValueError("Changed patient")
        with np.load(path) as a:
            scores = rank(a["x"], models) if oof is None else oof[a["index"]]
        file = dest / meta["file"]
        np.savez(file, scores=scores)
        index.append(dict(meta, scores=sha(file)))
    save(dest / "index.json", index)
    print(db, len(index), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=("development", *SOURCES))
    with threadpool_limits(1):
        for db in parser.parse_args().sources:
            prepare(db)
