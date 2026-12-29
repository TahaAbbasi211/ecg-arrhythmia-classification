"""Extract candidate timelines and verification evidence before reference matching."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.cpa_data import manifest as first, relative, fetch
from scripts.cpa_repeat import manifest as second
from scripts.cpa_quality import centers
from scripts.rsn_data import manifest
from scripts.rsn_stress import manifest as stress
from scripts.rsn_baseline import baseline, classify, load
from src.rsn import normalize, eligible, verify
from src.research import RUN


def candidates(signal, fs, person, p):
    clean, veto = normalize(signal, fs)
    if not eligible(len(p), len(signal), fs, veto):
        return {}
    q, calls = classify(clean, fs, person)
    features = verify(clean, veto, fs, q)
    return dict(q=q, calls=calls, old_veto=veto[np.rint(p * fs / 360).astype(int)], **features)


def path(k):
    return RUN / f"rsn-candidates-{k}.npz"


def build(k):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    records = {**first(), **second()}
    hashes = records[k]["hashes"] if k in records else {**manifest(), **stress()}[k]
    for ext, h in hashes.items():
        fetch(relative(k) + "." + ext, h)
    with threadpool_limits(1):
        p, pred = baseline(k)
        signal, fs = load(k)
        features = candidates(signal, fs, "icentia-" + k, p)
        if features:
            lo, mid, hi = np.quantile(signal, [0.02, 0.5, 0.98])
            width = 4 * (hi - lo)
            features["clip"] = centers(np.clip(signal, mid - width, mid + width), fs)
    np.savez(path(k), p=p, pred=pred, **features)
    print(k, len(p), len(features.get("q", [])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", action="store_true")
    args = parser.parse_args()
    keys = {**manifest(), **stress()} if args.confirmation else {**first(), **second()}
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build, keys))
