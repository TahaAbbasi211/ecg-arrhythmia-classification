"""Prepare aligned development outcomes separately from label-free QRS features."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.vq_cache import development, features, stamp
from scripts.lpr_audit import labels
from scripts.rsn_metrics import reference
from scripts.verify_assets import digest
from src.research import RUN, REPORT

DATA = RUN / "vq-development.npz"
TARGET = "p00705"


def provenance():
    return stamp() + ":" + digest(REPORT / "regime-guard-results.json")


def sample(k):
    (p, pred), data = features(k)
    t, y = reference(k)
    active = pred == 1
    for tol in (36, 54):
        data["ref" + str(tol)] = labels(p, t, y, tol)[active]
    return dict(data, peaks=p[active], patient=np.repeat(k, active.sum()))


def collect():
    old = development()
    keys = [k for k, v in old.items() if v["36"]["adaptive"]["calls"][0]]
    with ProcessPoolExecutor(3) as cpu:
        rows = list(cpu.map(sample, keys))
    for k, r in zip(keys, rows, strict=True):
        for t in ("36", "54"):
            counts = np.bincount(r["ref" + t], minlength=6)
            counts[4] = 0
            np.testing.assert_equal(counts, np.asarray(old[k][t]["adaptive"]["cm"])[:, 1])
    np.savez(DATA, **{n: np.concatenate([r[n] for r in rows]) for n in rows[0]}, stamp=provenance())


def dataset():
    with np.load(DATA) as file:
        data = dict(file)
    if data.pop("stamp").item() != provenance():
        raise ValueError("Rebuild development data")
    return data


if __name__ == "__main__":
    collect()
