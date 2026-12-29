"""Cache the previous policy on the locked single-lead Icentia11k evaluation cohort."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
import wfdb
from scripts.cpa_data import ROOT, download, manifest, relative
from scripts.cpa_cache import store, cache, group
from scripts.rbf_external import grid, prepare, sanitize_signal, references


def build(key):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    item = ("icentia", key)
    path = str(ROOT / relative(key))
    raw = wfdb.rdrecord(path)
    if raw.fs != 250 or raw.n_sig != 1:
        raise ValueError("Unexpected signal")
    signal = sanitize_signal(raw.p_signal[:, 0], raw.fs)
    with threadpool_limits(1):
        a = grid(np.repeat(signal[:, None], 2, axis=1), raw.fs, group(item))
        out = prepare(a, group(item))
    ann = wfdb.rdann(path, "atr")
    ids = np.flatnonzero(np.asarray(ann.symbol) != "+")
    times = np.rint(ann.sample[ids] * 360 / raw.fs).astype(int)
    labels = np.array(["NSVFQ".index(ann.symbol[i]) for i in ids], int)
    counts = manifest()[key]["counts"]
    if {s: ann.symbol.count(s) for s in counts} != counts:
        raise ValueError("Annotation mismatch")
    y, _ = references(a["p"], times, labels)
    out.update(y=y, times=times, labels=labels, **{k: a[k] for k in ("p", "base", "keep")})
    store(out, item)
    print(key, len(a["p"]), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as io, ProcessPoolExecutor(3) as pool:
        jobs = []
        for key in io.map(download, manifest()):
            if not cache("icentia", key).exists():
                jobs.append(pool.submit(build, key))
        for job in jobs:
            job.result()
