"""Secondary ST Change check, using every two-channel record from the earlier F controls."""

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import wfdb
from scripts.tcp_fetch import FILE
from scripts.mlf_data import ROOT, fetch
from scripts.lsb_mgh import grid, store, previous_layer, ccm_layer, references, AAMI_MAP


def items():
    return [("stdb", str(n)) for n in (*range(300, 313), 318, 324, 325, 326, 327)]


def build(item):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    db, key = item
    for ext, h in json.loads(FILE.read_text())[db][key].items():
        fetch(db, key + "." + ext, h)
    path = str(ROOT / db / key)
    data = wfdb.rdrecord(path)
    if data.n_sig != 2 or data.fs != 360:
        raise ValueError(key)
    with threadpool_limits(1):
        a = grid(data.p_signal, 360, "stdb-" + key)
    ann = wfdb.rdann(path, "atr")
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP], int)
    times = ann.sample[ids].astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    y, _ = references(a["p"], times, labels)
    a.update(y=y, times=times, labels=labels)
    store(item, a)
    previous_layer(item)
    ccm_layer(item)
    print(key, len(a["p"]), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build, items()))
