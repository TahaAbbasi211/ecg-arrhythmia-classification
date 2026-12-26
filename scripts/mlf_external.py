"""Pin first ten minutes and a separate F-enriched block per record in two external databases."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
import numpy as np
import wfdb
from scripts.mlf_data import ROOT, fetch, manifest

SOURCES = ("ltstdb", "sddb")
SIZE = 600 * 250


def chunk(db, key, start, h, expected=None):
    if (
        h.fs != 250
        or h.n_sig not in (2, 3)
        or set(h.fmt) != {"212"}
        or start % SIZE
        or start + SIZE > h.sig_len
    ):
        raise ValueError(f"Unexpected WFDB layout {key}")
    width = SIZE * h.n_sig * 3 // 2
    offset = start * h.n_sig * 3 // 2
    file = ROOT / db / f"{key}-{start}.bin"
    total = h.sig_len * h.n_sig * 3 // 2
    end = offset + width - 1
    if not file.exists():
        for attempt in range(5):
            try:
                req = Request(
                    f"https://physionet.org/files/{db}/1.0.0/{key}.dat",
                    headers={"Range": f"bytes={offset}-{end}"},
                )
                with urlopen(req, timeout=100) as stream:
                    if stream.status != 206 or stream.headers.get("Content-Range") not in {
                        f"bytes {offset}-{end}/{n}" for n in (total, total + 1)
                    }:
                        raise OSError(
                            "Unexpected server range " + str(stream.headers.get("Content-Range"))
                        )
                    raw = stream.read()
                if len(raw) != width:
                    raise OSError("Incomplete signal")
                if expected and hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError("Changed signal")
                file.write_bytes(raw)
                break
            except (OSError, IncompleteRead):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    raw = file.read_bytes()
    if len(raw) != width or (expected and hashlib.sha256(raw).hexdigest() != expected):
        raise ValueError("Invalid cached signal")
    return raw


def decode(raw, h):
    """WFDB format 212. The lower and upper nibbles store the two sign bits."""
    u = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int16)
    d = np.column_stack([u[:, 0] + ((u[:, 1] & 15) << 8), u[:, 2] + ((u[:, 1] >> 4) << 8)])
    d[d >= 2048] -= 4096
    d = d.reshape(-1, h.n_sig).astype(float)
    d[d == -2048] = np.nan
    return (d - np.asarray(h.baseline)) / np.asarray(h.adc_gain)


def prepare(db):
    path = Path(f"configs/mlf-{db}.json")
    size = 86 if db == "ltstdb" else 12
    hashes = manifest(db)
    locked = json.loads(path.read_text()) if path.exists() else None

    def record(key):
        files = {key + ext: hashes[key + ext] for ext in (".hea", ".atr")}
        for name, value in files.items():
            fetch(db, name, value)
        h = wfdb.rdheader(str(ROOT / db / key))
        ann = wfdb.rdann(str(ROOT / db / key), "atr")
        f = ann.sample[np.asarray(ann.symbol) == "F"]
        counts = np.bincount(f // SIZE, minlength=h.sig_len // SIZE)[: h.sig_len // SIZE]
        starts = {"first": 0}
        if counts[1:].max() > 0:
            starts["enriched"] = int((counts[1:].argmax() + 1) * SIZE)
        rows = {}
        for name, start in starts.items():
            expected = locked[key]["blocks"][name]["sha256"] if locked else None
            raw = chunk(db, key, start, h, expected)
            rows[name] = dict(start=start, sha256=hashlib.sha256(raw).hexdigest())
        return dict(
            patient=key[:-1] if db == "ltstdb" else key, files=files, leads=h.sig_name, blocks=rows
        )

    keys = sorted(f[:-4] for f in hashes if f.endswith(".atr") and "/" not in f)
    if len(keys) != size or (db == "ltstdb" and len({k[:-1] for k in keys}) != 80):
        raise ValueError("Unexpected external cohort")
    output = {}
    with ThreadPoolExecutor(5) as pool:
        futures = {k: pool.submit(record, k) for k in keys}
        for k, r in futures.items():
            try:
                output[k] = r.result()
                print(k, len(output[k]["blocks"]), flush=True)
            except Exception as exc:
                print(k, repr(exc), flush=True)
    if len(output) != size or (locked and output != locked):
        raise ValueError("Incomplete or changed external cohort")
    if not locked:
        path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    for db in SOURCES:
        prepare(db)
