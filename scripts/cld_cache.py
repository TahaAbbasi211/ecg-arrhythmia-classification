"""Run frozen NCV on later segments. Cache predictions before any new fitting."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import wfdb
from scripts.ibv_followup import download, waveform
from scripts.ncv_review import infer
from scripts.ncv_reserve import FILE, fetch
from scripts.ncv_train import read, digest
from scripts.lpr_audit import labels
from scripts.rsn_metrics import measure
from src.research import REPORT, RUN

TARGETS = ("p07416", "p07203", "p03786")


def stamp(r):
    return ":".join(
        [
            r["hashes"]["dat"],
            r["hashes"]["atr"],
            digest(REPORT / "ncv-frozen.json"),
            digest(Path("scripts/ncv_review.py")),
        ]
    )


def predict(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    torch.set_num_threads(1)
    download(item)
    with threadpool_limits(1):
        p, _, pred, info, x, ok = infer(*waveform(r), "icentia-" + k)
    keep = ~info["active"]
    np.savez(RUN / f"cld-{k}.npz", p=p, pred=pred, x=x[keep], ok=ok[keep], stamp=stamp(r))
    return k


def annotated(k, r):
    with np.load(RUN / f"cld-{k}.npz") as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp(r):
        raise ValueError("Stale NCV predictions")
    path = fetch(r["segment"] + ".atr", r["hashes"]["atr"])
    ann = wfdb.rdann(str(path.with_suffix("")), "atr")
    keep = np.flatnonzero(np.asarray(ann.symbol) != "+")
    d["t"] = np.rint(ann.sample[keep] * 360 / 250).astype(int)
    d["y"] = np.array(["NSVFQ".index(ann.symbol[i]) for i in keep], int)
    for tol in (36, 54):
        d[f"ref{tol}"] = labels(d["p"], d["t"], d["y"], tol)[d["pred"] == 1]
    return d


def prepare(records):
    with ProcessPoolExecutor(4) as pool:
        for i, job in enumerate(
            as_completed([pool.submit(predict, item) for item in records.items()]), 1
        ):
            print(i, job.result(), flush=True)


def later():
    records = json.loads(FILE.read_text())["records"]
    return {k: records[k] for k in sorted(records, key=lambda k: k not in TARGETS)}


if __name__ == "__main__":
    prepare(later())
    for k, r in later().items():
        d = annotated(k, r)
        for t in (36, 54):
            cm = measure(d["p"], d["t"], d["y"], t, d["pred"])["cm"]
            np.testing.assert_equal(cm, read("ncv-confirmation")["records"][k][str(t)]["adaptive"]["cm"])
