"""Align past development events for temporal contrast training. No held labels."""

import numpy as np
from scripts.acp_cache import cache
from scripts.dro_report import read
from scripts.lpr_audit import labels, reference
from scripts.lrc_data import history, download
from src.arm import policy
from src.research import RUN


def development():
    old = read("arm-results")["records"]
    return old["development"] | old["held"] | read("arm-replication")["records"]


def path(k):
    return RUN / f"lrc-truth-{k}.npz"


def build(k, hashes):
    download((k, hashes))
    with np.load(cache(k)) as data:
        a = dict(data)
    p, pred = policy(a, read("arm-frozen")["threshold"])[0]["adaptive"]
    ix = np.flatnonzero(pred == 1)
    if len(ix):
        t, y = reference(k)
        truth = np.stack([labels(p, t, y, tol)[ix] for tol in (36, 54)])
    else:
        truth = np.empty((2, 0), int)
    np.savez(path(k), peaks=p[ix], truth=truth)


if __name__ == "__main__":
    hashes = history()
    for i, k in enumerate(sorted(development()), 1):
        build(k, hashes[k])
        if i % 25 == 0:
            print(i, flush=True)
