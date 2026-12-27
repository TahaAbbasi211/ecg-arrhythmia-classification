"""Inventory public WFDB reference annotations and fetch checksum-verified records on demand."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen
import wfdb

ROOT = Path(tempfile.gettempdir()) / "biovanta-mlf"
SOURCES = ("slpdb", "nsrdb", "ltstdb", "sddb", "ahadb", "stdb", "ltafdb", "leipzig-heart-center-ecg")


def fetch(db, name, digest=None):
    if db not in SOURCES or Path(name).name != name:
        raise ValueError("Invalid source")
    path = ROOT / db / name
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            if path.exists():
                raw = path.read_bytes()
            else:
                with urlopen(f"https://physionet.org/files/{db}/1.0.0/{name}", timeout=120) as stream:
                    raw = stream.read()
            if digest and hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Changed file " + name)
            if not path.exists():
                path.write_bytes(raw)
            return path
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def manifest(db):
    lines = fetch(db, "SHA256SUMS.txt").read_text().splitlines()
    return {f: h for h, f in (line.split(maxsplit=1) for line in lines)}


def inventory(db):
    hashes = manifest(db)

    def count(name):
        path = fetch(db, name, hashes[name])
        a = wfdb.rdann(str(path.with_suffix("")), "atr")
        return name, a.symbol.count("F")

    with ThreadPoolExecutor(4) as pool:
        for name, n in pool.map(count, sorted(f for f in hashes if f.endswith(".atr") and "/" not in f)):
            print(db, name, n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=SOURCES)
    for db in parser.parse_args().sources:
        inventory(db)
