"""Sample a separate S-enriched hour per Long-Term AF and NSRDB recording."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import wfdb
from scripts.mlf_data import fetch
from scripts.pv_base import CACHE
from scripts.rs_nsr import KEYS, part
from scripts.rs_fetch import FILE_NEW
from src.pipeline import AAMI_MAP
from src.research import save

FILE = Path("configs/encoder-external.json")
NSR = Path("configs/residual-nsrdb.json")
HOUR = 128 * 3600


def acquire(item):
    db, k, checks = item
    root = CACHE / "encoder-extra" / db
    root.mkdir(exist_ok=True, parents=True)
    for ext in ("hea", "atr"):
        name = f"{k}.{ext}"
        (root / name).write_bytes(fetch(db, name, checks[ext]).read_bytes())
    header = wfdb.rdheader(str(root / k))
    ann = wfdb.rdann(str(root / k), "atr")
    width = 3 if db == "nsrdb" else 4
    if header.fs != 128 or header.fmt != (["212"] * 2 if width == 3 else ["16"] * 2):
        raise ValueError("Unexpected signal encoding")
    hours = header.sig_len // HOUR
    counts = np.bincount(
        ann.sample[np.array([AAMI_MAP.get(s) == "S" for s in ann.symbol])] // HOUR, minlength=hours
    )[:hours]
    first = int(db == "ltafdb")
    hour = first + int(np.argmax(counts[first:]))
    start = hour * HOUR * width
    dest = root / f"{k}.dat"
    if not dest.exists():
        end = start + HOUR * width
        raw = b"".join(part((k, i, min(i + 2**20, end)), db) for i in range(start, end, 2**20))
        dest.write_bytes(raw)
    if dest.stat().st_size != HOUR * width:
        raise ValueError("Incomplete new window")
    return f"{db}-{k}", dict(hour=hour, segment=sha256(dest.read_bytes()).hexdigest())


def signal(db, k, item):
    path = CACHE / "encoder-extra" / db / k
    if sha256(path.with_suffix(".dat").read_bytes()).hexdigest() != item["segment"]:
        raise ValueError("Changed external signal")
    start = item["hour"] * HOUR
    r = wfdb.rdrecord(str(path), sampto=HOUR, physical=db == "ltafdb")
    ann = wfdb.rdann(str(path), "atr", sampfrom=start, sampto=start + HOUR - 1)
    ids = [i for i, s in enumerate(ann.symbol) if s in AAMI_MAP]
    times = np.rint((ann.sample[ids] - start) * 360 / 128).astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    return r.p_signal if db == "ltafdb" else r.d_signal.astype(float) / 200, times, labels


if __name__ == "__main__":
    nsr = json.loads(NSR.read_text())
    tasks = [("nsrdb", k, nsr[k]) for k in KEYS] + [
        ("ltafdb", k, r) for k, r in json.loads(FILE_NEW.read_text()).items()
    ]
    with ThreadPoolExecutor(6) as pool:
        rows = dict(pool.map(acquire, tasks))
    if FILE.exists() and rows != json.loads(FILE.read_text()):
        raise ValueError("Changed external cohort")
    save(FILE, rows)
    print(len(rows))
