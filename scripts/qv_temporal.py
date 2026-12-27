"""Reserve minutes 60–90 of 56 LTAFDB recordings for temporal validation."""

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
from scripts.pv_base import CACHE, events
from scripts.pv_fetch import FOLDER, MANIFEST as FIRST
from scripts.pv_replication import DIR, MANIFEST as SECOND, records
from scripts.sp_fetch import FILE
from scripts.s_data import references
from scripts.train_v3 import fast_filtfilt_sos
from src.peak_validation import extract
from src.pipeline import AAMI_MAP
from src.research import save

TEMPORAL = "af90"
MANIFEST = Path("configs/qv-temporal.json")
ROOT = CACHE / "temporal"
START = 3600 * 128
END = 5400 * 128


def sources():
    groups = json.loads(FILE.read_text()) | records()
    hashes = json.loads(FIRST.read_text()) | json.loads(SECOND.read_text())
    if len(groups) != 56 or groups.keys() != hashes.keys():
        raise ValueError("Invalid temporal split")
    return {k: dict(v, hour=hashes[k]) for k, v in groups.items()}


def acquire(item):
    key, checks = item
    source = FOLDER if key in json.loads(FIRST.read_text()) else DIR
    for ext in ("hea", "atr"):
        name = f"{key}.{ext}"
        data = (source / name).read_bytes()
        if sha256(data).hexdigest() != checks[ext]:
            raise ValueError("Changed metadata")
        (ROOT / name).write_bytes(data)
    path = ROOT / f"{key}.dat"
    if path.exists():
        data = path.read_bytes()
    else:
        prefix = (source / path.name).read_bytes()
        if sha256(prefix).hexdigest() != checks["hour"]:
            raise ValueError("Changed first hour")
        url = f"https://physionet.org/files/ltafdb/1.0.0/{path.name}"
        for attempt in range(5):
            try:
                lo = 4 * START if attempt < 2 else 0
                hi = 4 * END
                request = Request(url, headers={"Range": f"bytes={lo}-{hi - 1}"})
                with urlopen(request, timeout=60) as response:
                    if response.status == 206:
                        if not response.headers.get("Content-Range", "").startswith(
                            f"bytes {lo}-{hi - 1}/"
                        ):
                            raise ValueError("Incorrect range")
                    else:
                        lo = 0
                    data = prefix[:lo] + response.read(hi - lo)
                    if len(data) != hi or data[: len(prefix)] != prefix:
                        raise ValueError("Incomplete recording")
                break
            except (OSError, ValueError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        path.write_bytes(data)
    if len(data) != 4 * END or sha256(data[: 4 * START]).hexdigest() != checks["hour"]:
        raise ValueError("Wrong length or alignment")
    print("verified", key, flush=True)
    return key, sha256(data).hexdigest()


def recording(key):
    path = ROOT / key
    checks = sources()[key]
    checks["dat"] = json.loads(MANIFEST.read_text())[key]
    for ext in ("hea", "atr", "dat"):
        if sha256(path.with_suffix("." + ext).read_bytes()).hexdigest() != checks[ext]:
            raise ValueError("Changed source")
    r = wfdb.rdrecord(str(path), sampfrom=START, sampto=END)
    if r.fs != 128 or r.p_signal.shape != (END - START, 2):
        raise ValueError("Unexpected signal")
    return r.p_signal, r.fs


def generate(keys):
    import torch
    from scripts.rs_full import segment
    from scripts.tcp_external import models

    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = models()
        for key in keys:
            signal, fs = recording(key)
            p, x = extract(signal, fs, fast_filtfilt_sos)
            data, primary = segment(*signal.T, fs, bundle)
            np.testing.assert_array_equal(p, primary)
            base = data["base"]
            ann = wfdb.rdann(str(ROOT / key), "atr", sampfrom=START, sampto=END - 1)
            use = [j for j, s in enumerate(ann.symbol) if s in AAMI_MAP]
            times = np.rint((ann.sample[use] - START) * 360.0 / fs).astype(int)
            labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[j]]) for j in use], int)
            y, m = references(p, times, labels)
            np.savez(
                cache_file(TEMPORAL, key),
                p=p,
                x=x,
                base=base,
                times=times,
                labels=labels,
                y=y,
                cm=events(y, base, m),
            )
            print("extracted", key, len(p), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    n = parser.parse_args().workers
    ROOT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(n) as pool:
        result = dict(pool.map(acquire, sources().items()))
    if MANIFEST.exists() and json.loads(MANIFEST.read_text()) != result:
        raise ValueError("Changed temporal data")
    save(MANIFEST, result)
    with ProcessPoolExecutor(n) as pool:
        list(pool.map(generate, [list(result)[i::n] for i in range(n)]))
