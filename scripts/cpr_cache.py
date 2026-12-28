"""Cache the retained V candidates after the locked multiscale policy."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scripts.dig_cache import parts
from scripts.dro_report import read
from scripts.mst_report import inputs, extra_tasks, patient
from scripts.pv_base import CACHE
from scripts.tg_ltstdb import FILE, DB
from src.mst_guard import guarded


def cohorts():
    return dict(**parts(), additional=extra_tasks())


def links():
    ids = read("svc-summary")["links"]
    ids[DB] = {k: r["patient"] for k, r in json.loads(FILE.read_text()).items()}
    return ids


def cache(d, k):
    return CACHE / f"cpr-{d}-{k}.npz"


@lru_cache(None)
def settings():
    import torch
    from src.mst_model import restore

    torch.set_num_threads(1)
    model = read("mst-frozen")["models"]["full"]
    return model, [restore(r) for r in model["family"]]


def residual(prior, keep, idx, x, w):
    from src.mst_model import predict

    model, nets = settings()
    z = predict(w, x, nets, model["center"], model["scale"])
    updated, p, sd, route = guarded(prior, keep, idx, x, z, model["calibration"])
    take = route == 0
    return dict(prior=updated, idx=idx[take], x=x[take], prob=p[take], sd=sd[take])


def build(item):
    d, k = item
    row, prior, keep, idx, x, w = inputs(d, k)
    values = residual(prior, keep, idx, x, w)
    np.savez_compressed(cache(d, k), **values, keep=keep, **row)
    return len(values["idx"])


def collect(items):
    mapping = links()
    rows = []
    for d, k in items:
        with np.load(cache(d, k)) as a:
            idx = a["idx"]
            if len(idx):
                rows.append(
                    (
                        a["x"],
                        a["prob"],
                        a["sd"],
                        a["y"][idx],
                        np.repeat(patient(d, k, mapping), len(idx)),
                    )
                )
    return [np.concatenate(v) for v in zip(*rows, strict=True)]


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for name, items in cohorts().items():
            counts = list(pool.map(build, items, chunksize=8))
            print(name, len(counts), sum(counts), flush=True)
