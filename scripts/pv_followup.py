"""Run the unchanged comparator on a separate half-hour without carrying over the first block."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.pv_cache import cache_file
from scripts.pv_fetch import MANIFEST, FOLDER
from scripts.pv_base import HOLD, metadata, events
from scripts.sp_fetch import FILE
from scripts.s_data import references
from scripts.train_v3 import fast_filtfilt_sos
from src.peak_validation import extract
from src.pipeline import AAMI_MAP

FOLLOW = "af_later"


def generate(keys):
    import torch
    from scripts.rs_full import segment
    from scripts.tcp_external import models

    torch.set_num_threads(1)
    original = json.loads(FILE.read_text())
    hashes = json.loads(MANIFEST.read_text())
    start = 1800 * 128
    with threadpool_limits(1):
        bundle = models()
        for key in keys:
            path = FOLDER / key
            for ext in ("hea", "atr", "dat"):
                check = hashes[key] if ext == "dat" else original[key][ext]
                if sha256(path.with_suffix("." + ext).read_bytes()).hexdigest() != check:
                    raise ValueError("Changed source")
            r = wfdb.rdrecord(str(path), sampfrom=start, sampto=2 * start)
            if r.fs != 128 or r.p_signal.shape != (start, 2):
                raise ValueError("Unexpected follow-up")
            p, x = extract(r.p_signal, r.fs, fast_filtfilt_sos)
            data, primary = segment(*r.p_signal.T, r.fs, bundle)
            np.testing.assert_array_equal(p, primary)
            base = data["base"]
            ann = wfdb.rdann(str(path), "atr")
            use = [
                j
                for j, s in enumerate(ann.symbol)
                if s in AAMI_MAP and start <= ann.sample[j] < 2 * start
            ]
            labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[j]]) for j in use], int)
            times = np.rint((ann.sample[use] - start) * 360.0 / r.fs).astype(int)
            y, m = references(p, times, labels)
            np.savez(
                cache_file(FOLLOW, key),
                p=p,
                x=x,
                base=base,
                y=y,
                cm=events(y, base, m),
                times=times,
                labels=labels,
            )
            print(key, len(p), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    records = list(metadata(HOLD))
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(generate, [records[i :: args.workers] for i in range(args.workers)]))
