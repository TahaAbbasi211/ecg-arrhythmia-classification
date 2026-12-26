"""Cache the locked meta-encoder representations, using disjoint folds in development."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from scripts.dro_data import CACHE, sha
from scripts.shot_data import OUT, SOURCES
from scripts.shot_study import load
from scripts.verify_assets import digest
from src.research import save
from src.shot_encoder import embed

ROOT = CACHE / "active"


def prepare(db, bundle):
    cfg, models = bundle
    directory = OUT / db
    if digest(directory / "index.json") != cfg["cohorts"][db]:
        raise ValueError("Changed few-shot inputs")
    folder = ROOT / db
    folder.mkdir(exist_ok=True, parents=True)
    index = []
    if db == "development":
        scores = {k: np.load(CACHE / f"shot-{k}.npy", mmap_mode="r") for k in models}
    for row in json.loads((directory / "index.json").read_text()):
        path = directory / row["file"]
        if sha(path) != row["sha256"]:
            raise ValueError("Changed input")
        with np.load(path) as a:
            if db == "development":
                idx = a["index"]
                z = {k: v[idx] for k, v in scores.items()}
            else:
                x = a["x"]
                z = {k: embed(*model, x) for k, model in models.items()}
        dest = folder / row["file"]
        np.savez(dest, **z)
        index.append(dict(row, embedding=sha(dest)))
    save(folder / "index.json", index)
    print(db, len(index), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = load()
        for db in ("development", *SOURCES):
            prepare(db, bundle)
