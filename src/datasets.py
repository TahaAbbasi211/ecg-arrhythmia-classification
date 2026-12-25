"""Frozen manifests from PhysioNet RECORDS and SHA256SUMS.txt."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
from http.client import IncompleteRead
import json
import time
from urllib.request import urlopen
import numpy as np
import wfdb

DATABASES = ("mitdb", "svdb", "nstdb")
AVAILABLE = (*DATABASES, "incartdb", "edb", "ltdb", "ltafdb")


def spec(db):
    if db not in AVAILABLE:
        raise ValueError(db)
    return json.loads(Path(f"configs/{db}.json").read_text())


def acquire(db, offline=False):
    cfg = spec(db)
    directory = Path(cfg["path"])
    directory.mkdir(exist_ok=True, parents=True)

    def fetch(item):
        file, digest = item
        dest = directory / file
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
                raise ValueError(
                    f"Checksum mismatch: {dest}. Preserve or move the file before retrying."
                )
            return
        if offline:
            raise FileNotFoundError(dest)
        url = f"https://physionet.org/files/{db}/{cfg['version']}/{file}"
        for attempt in range(5):
            try:
                with urlopen(url, timeout=90) as response:
                    raw = response.read()
                if hashlib.sha256(raw).hexdigest() != digest:
                    raise OSError("Invalid download " + url)
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(raw)
                tmp.replace(dest)
                return
            except (OSError, IncompleteRead):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, cfg["sha256"].items()))


def validate(db):
    acquire(db, offline=True)
    c = spec(db)
    metadata = {}
    for record in c["records"]:
        path = str(Path(c["path"]) / record)
        r = wfdb.rdrecord(path)
        if r.fs != c["fs"] or not all(r.sig_name) or len(r.p_signal) != r.sig_len:
            raise ValueError(path)
        at_end = 0
        n = 0
        if record + ".atr" in c["sha256"]:
            a = wfdb.rdann(path, "atr")
            n = len(a.sample)
            at_end = int((a.sample == r.sig_len).sum())
            if (
                not n
                or not all(a.symbol)
                or np.any(np.diff(a.sample) < 0)
                or a.sample[0] < 0
                or a.sample[-1] > r.sig_len
                or (at_end and (db, record, at_end) != ("svdb", "860", 1))
            ):
                raise ValueError(f"Invalid annotations: {path}")
        metadata[record] = dict(
            fs=r.fs,
            leads=r.sig_name,
            samples=r.sig_len,
            annotations=n,
            boundary_annotations=at_end,
            missing=int((~np.isfinite(r.p_signal)).sum()),
        )
    Path(c["path"], "metadata.json").write_text(json.dumps(metadata, indent=2, default=int))
    print(db, c["version"], len(metadata), "verified")
