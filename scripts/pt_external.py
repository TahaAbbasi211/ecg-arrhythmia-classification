"""Evaluate the frozen S/V comparator on disjoint LTDB and Long-Term AF IDs."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.pt_cache import cache
from scripts.pv_cache import cache_file
from scripts.pv_review import LABELS, template_audit
from scripts.s_data import references
from scripts.train_v3 import fast_filtfilt_sos
from src.datasets import spec, acquire
from src.peak_validation import extract
from src.pipeline import AAMI_MAP
from src.pt_timing import features


def jobs():
    return [(db, k) for db in ("ltdb", "ltafdb") for k in spec(db)["records"]]


def hours():
    return [(f"{db}_{h}", k) for db, k in jobs() for h in range(6)]


def prepare(root, db, k, bundle, selected=None):
    from scripts.rs_full import segment

    path = str(root / k)
    fs = 128
    for h in range(6) if selected is None else [selected]:
        group = f"{db}_{h}"
        start = h * 3600 * fs
        stop = start + 3600 * fs
        # NSRDB files contain only the selected hour of signal and original annotation times.
        offset = 0 if db == "nsrdb" else start
        r = wfdb.rdrecord(
            path, sampfrom=offset, sampto=offset + 3600 * fs, channels=[0, 1], physical=db == "ltafdb"
        )
        signal = r.p_signal if db == "ltafdb" else r.d_signal.astype(float) / 200
        if r.fs != fs or signal.shape != (3600 * fs, 2):
            raise ValueError("Invalid signal dimensions")
        p, x = extract(signal, fs, fast_filtfilt_sos)
        row, original = segment(*signal.T, fs, bundle)
        np.testing.assert_array_equal(p, original)
        base = row["base"]
        audit = template_audit(signal, fs, p, base, x, True, True, True)
        keep = np.array([a[-1] != "EXCLUDED" for a in audit])
        prior = np.array(
            [LABELS.index(a[-1]) if valid else b for a, b, valid in zip(audit, base, keep, strict=True)]
        )
        args = signal, fs, p, base, prior, keep, fast_filtfilt_sos
        idx, z = features(*args)
        _, raw = features(*args, subtract=False)
        np.savez_compressed(cache(group, k), p=p, prior=prior, keep=keep, idx=idx, x=z, raw=raw)
        ann = wfdb.rdann(path, "atr", sampfrom=start, sampto=stop - 1)
        use = [i for i, s in enumerate(ann.symbol) if s in AAMI_MAP]
        times = np.rint((ann.sample[use] - start) * 360 / fs).astype(int)
        labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in use], int)
        y, _ = references(p, times, labels)
        np.savez_compressed(cache_file(group, k), p=p, base=base, times=times, labels=labels, y=y)
        print(group, k, len(p), len(idx), flush=True)


def batch(items, folder):
    import torch
    from scripts.tcp_external import models

    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = models()
        for db, k in items:
            root = Path(spec(db)["path"]) if db == "ltdb" else folder
            prepare(root, db, k, bundle)


if __name__ == "__main__":
    from scripts.vf_data import verified_prefixes

    acquire("ltdb", offline=True)
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(4) as pool:
        folder = Path(tmp)
        verified_prefixes(spec("ltafdb"), folder)
        tasks = [pool.submit(batch, jobs()[i::4], folder) for i in range(4)]
        for t in tasks:
            t.result()
