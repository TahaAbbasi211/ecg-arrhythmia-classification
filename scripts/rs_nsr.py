"""Inventory all NSRDB annotations and verify complete F-positive records."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
import wfdb
from scripts.mlf_data import ROOT, manifest, fetch

DB = "nsrdb"
KEYS = ("16265", "16786")


def part(item, db=DB):
    key, lo, hi = item
    url = f"https://physionet.org/files/{db}/1.0.0/{key}.dat"
    for attempt in range(4):
        try:
            request = Request(url, headers={"Range": f"bytes={lo}-{hi - 1}"})
            with urlopen(request, timeout=100) as stream:
                if stream.status != 206 or not stream.headers.get("Content-Range", "").startswith(
                    f"bytes {lo}-{hi - 1}/"
                ):
                    raise ValueError("Invalid byte range")
                data = stream.read()
                if len(data) != hi - lo:
                    raise ValueError("Truncated recording")
            print(key, lo, flush=True)
            return data
        except (ValueError, OSError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prepare():
    files = manifest(DB)
    keys = sorted(k[:-4] for k in files if k.endswith(".atr") and "/" not in k)
    records = {}
    for key in keys:
        a = fetch(DB, key + ".atr", files[key + ".atr"])
        n = wfdb.rdann(str(a.with_suffix("")), "atr").symbol.count("F")
        records[key] = dict(F=n, atr=files[key + ".atr"])
    if len(records) != 18 or tuple(k for k in keys if records[k]["F"]) != KEYS:
        raise ValueError("Different F inventory")
    for key in KEYS:
        path = ROOT / DB / key
        fetch(DB, key + ".hea", files[key + ".hea"])
        h = wfdb.rdheader(str(path))
        if h.fmt != ["212", "212"] or h.fs != 128:
            raise ValueError("Unexpected NSRDB encoding")
        dat = path.with_suffix(".dat")
        if not dat.exists():
            size = 3 * h.sig_len
            chunk = 2**20
            spans = [(key, i, min(i + chunk, size)) for i in range(0, size, chunk)]
            with ThreadPoolExecutor(6) as pool:
                raw = b"".join(pool.map(part, spans))
            if sha256(raw).hexdigest() != files[key + ".dat"]:
                raise ValueError("Corrupt signal")
            dat.write_bytes(raw)
        fetch(DB, key + ".dat", files[key + ".dat"])
        records[key].update(hea=files[key + ".hea"], dat=files[key + ".dat"])
        print("verified", key, flush=True)
    if records != json.loads(Path("configs/residual-nsrdb.json").read_text()):
        raise ValueError("NSRDB source inventory changed")


if __name__ == "__main__":
    prepare()
