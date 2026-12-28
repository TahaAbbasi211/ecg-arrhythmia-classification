"""Reserve minutes 60–90 of 56 LTAFDB recordings for temporal validation."""

import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from hashlib import sha256
from functools import partial
from typing import NamedTuple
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


CONFIRM = "af120"


class Window(NamedTuple):
    name: str
    folder: Path
    manifest: Path
    start: int
    end: int


INITIAL = Window(TEMPORAL, ROOT, MANIFEST, START, END)
FINAL = Window(CONFIRM, CACHE / "confirmation", Path("configs/qv-confirm.json"), END, 7200 * 128)
LATER = Window("af150", CACHE / "later", Path("configs/br-later.json"), FINAL.end, 9000 * 128)
CHECK = Window("af180", CACHE / "check", Path("configs/br-check.json"), LATER.end, 10800 * 128)
RHYTHM = Window("af240", CACHE / "rhythm", Path("configs/pr-af240.json"), CHECK.end, 14400 * 128)
REPLICATION = Window(
    "af300", CACHE / "rhythm-repeat", Path("configs/pr-af300.json"), RHYTHM.end, 18000 * 128
)
CLUSTERS = Window(
    "af360", CACHE / "clusters", Path("configs/svc-af360.json"), REPLICATION.end, 21600 * 128
)
WINDOWS = (INITIAL, FINAL, LATER, CHECK, RHYTHM, REPLICATION, CLUSTERS)


def sources():
    groups = json.loads(FILE.read_text()) | records()
    hashes = json.loads(FIRST.read_text()) | json.loads(SECOND.read_text())
    if len(groups) != 56 or groups.keys() != hashes.keys():
        raise ValueError("Invalid temporal split")
    return {k: dict(v, hour=hashes[k]) for k, v in groups.items()}


def acquire(item, window):
    key, checks = item
    source = FOLDER if key in json.loads(FIRST.read_text()) else DIR
    previous = checks["hour"]
    if window != INITIAL:
        parent = WINDOWS[WINDOWS.index(window) - 1]
        source = parent.folder
        previous = json.loads(parent.manifest.read_text())[key]
    for ext in ("hea", "atr"):
        name = f"{key}.{ext}"
        data = (source / name).read_bytes()
        if sha256(data).hexdigest() != checks[ext]:
            raise ValueError("Changed metadata")
        (window.folder / name).write_bytes(data)
    path = window.folder / f"{key}.dat"
    if path.exists():
        data = path.read_bytes()
    else:
        prefix = (source / path.name).read_bytes()
        if sha256(prefix).hexdigest() != previous:
            raise ValueError("Changed prefix")
        url = f"https://physionet.org/files/ltafdb/1.0.0/{path.name}"
        for attempt in range(5):
            try:
                lo = 4 * window.start if attempt < 2 else 0
                hi = 4 * window.end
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
    if len(data) != 4 * window.end or sha256(data[: 4 * window.start]).hexdigest() != previous:
        raise ValueError("Wrong length or alignment")
    print("verified", key, flush=True)
    return key, sha256(data).hexdigest()


def recording(key, window=INITIAL):
    path = window.folder / key
    checks = sources()[key]
    checks["dat"] = json.loads(window.manifest.read_text())[key]
    for ext in ("hea", "atr", "dat"):
        if sha256(path.with_suffix("." + ext).read_bytes()).hexdigest() != checks[ext]:
            raise ValueError("Changed source")
    r = wfdb.rdrecord(str(path), sampfrom=window.start, sampto=window.end)
    if r.fs != 128 or r.p_signal.shape != (window.end - window.start, 2):
        raise ValueError("Unexpected signal")
    return r.p_signal, r.fs


def generate(keys, window, reader=recording):
    import torch
    from scripts.rs_full import segment
    from scripts.tcp_external import models

    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = models()
        for key in keys:
            signal, fs = reader(key, window)
            p, x = extract(signal, fs, fast_filtfilt_sos)
            data, primary = segment(*signal.T, fs, bundle)
            np.testing.assert_array_equal(p, primary)
            base = data["base"]
            ann = wfdb.rdann(
                str(window.folder / key), "atr", sampfrom=window.start, sampto=window.end - 1
            )
            use = [j for j, s in enumerate(ann.symbol) if s in AAMI_MAP]
            times = np.rint((ann.sample[use] - window.start) * 360.0 / fs).astype(int)
            labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[j]]) for j in use], int)
            y, m = references(p, times, labels)
            np.savez(
                cache_file(window.name, key),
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
    group = parser.add_mutually_exclusive_group()
    for flag, block in (
        ("--confirmation", FINAL),
        ("--later", LATER),
        ("--check", CHECK),
        ("--rhythm", RHYTHM),
        ("--replication", REPLICATION),
        ("--clusters", CLUSTERS),
    ):
        group.add_argument(flag, dest="window", action="store_const", const=block)
    args = parser.parse_args()
    window = args.window or INITIAL
    n = args.workers
    window.folder.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(n) as pool:
        result = dict(pool.map(partial(acquire, window=window), sources().items()))
    if window.manifest.exists() and json.loads(window.manifest.read_text()) != result:
        raise ValueError("Changed temporal data")
    save(window.manifest, result)
    with ProcessPoolExecutor(n) as pool:
        list(pool.map(partial(generate, window=window), [list(result)[i::n] for i in range(n)]))
