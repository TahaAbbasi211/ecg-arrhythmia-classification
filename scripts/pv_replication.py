"""Evaluate different LTAFDB identifiers from two earlier temporal studies."""

import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.pv_cache import cache_file
from scripts.pv_base import metadata, DEV, HOLD, events
from scripts.s_data import references
from scripts.train_v3 import fast_filtfilt_sos
from scripts.tcp_fetch import FILE, EXTRA
from scripts.mlf_data import fetch
from src.peak_validation import extract
from src.pipeline import AAMI_MAP
from src.research import RUN, save

DIR = RUN / "peak-validation" / "replicate"
MANIFEST = Path("configs/pv-replication.json")
REPEAT = "af_repeat"
END = 3600 * 128


def records():
    combined = {
        k: v for path in (FILE, EXTRA) for k, v in json.loads(path.read_text())["ltafdb"].items()
    }
    if len(combined) != 28 or set(combined) & (set(metadata(DEV)) | set(metadata(HOLD))):
        raise ValueError("Invalid replication split")
    return combined


def acquire(item):
    key, checks = item
    for ext in ("atr", "hea"):
        name = f"{key}.{ext}"
        (DIR / name).write_bytes(fetch("ltafdb", name, checks[ext]).read_bytes())
    path = DIR / (key + ".dat")
    if not path.exists():
        url = f"https://physionet.org/files/ltafdb/1.0.0/{key}.dat"
        size = 4 * END
        for attempt in range(5):
            try:
                request = Request(url, headers={"Range": f"bytes=0-{size - 1}"})
                with urlopen(request, timeout=60) as stream:
                    if stream.status == 206 and not stream.headers.get("Content-Range", "").startswith(
                        f"bytes 0-{size - 1}/"
                    ):
                        raise ValueError("Unexpected range")
                    raw = stream.read(size)
                    if len(raw) != size:
                        raise ValueError("Truncated recording")
                path.write_bytes(raw)
                break
            except (OSError, ValueError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    if path.stat().st_size != 4 * END:
        raise ValueError("Incorrect file length")
    print("verified length", key, flush=True)
    return key, sha256(path.read_bytes()).hexdigest()


def generate(keys):
    import torch
    from scripts.rs_full import segment
    from scripts.tcp_external import models

    torch.set_num_threads(1)
    original = records()
    hashes = json.loads(MANIFEST.read_text())
    with threadpool_limits(1):
        bundle = models()
        for key in keys:
            path = DIR / key
            for ext in ("hea", "atr", "dat"):
                check = hashes[key] if ext == "dat" else original[key][ext]
                if sha256(path.with_suffix("." + ext).read_bytes()).hexdigest() != check:
                    raise ValueError("Changed source")
            r = wfdb.rdrecord(str(path), sampto=END)
            if r.fs != 128 or r.p_signal.shape != (END, 2):
                raise ValueError("Unexpected signal")
            p, x = extract(r.p_signal, r.fs, fast_filtfilt_sos)
            data, primary = segment(*r.p_signal.T, r.fs, bundle)
            np.testing.assert_array_equal(p, primary)
            base = data["base"]
            ann = wfdb.rdann(str(path), "atr", sampto=END - 1)
            use = [j for j, s in enumerate(ann.symbol) if s in AAMI_MAP]
            labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[j]]) for j in use], int)
            times = np.rint(ann.sample[use] * 360.0 / r.fs).astype(int)
            y, m = references(p, times, labels)
            np.savez(
                cache_file(REPEAT, key),
                p=p,
                x=x,
                base=base,
                y=y,
                cm=events(y, base, m),
                times=times,
                labels=labels,
            )
            print("extracted", key, len(p), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        result = dict(pool.map(acquire, records().items()))
    if MANIFEST.exists() and result != json.loads(MANIFEST.read_text()):
        raise ValueError("Changed replication manifest")
    save(MANIFEST, result)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(generate, [list(result)[i :: args.workers] for i in range(args.workers)]))
