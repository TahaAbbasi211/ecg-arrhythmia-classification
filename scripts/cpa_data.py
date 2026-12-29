"""Sample Icentia11k v1.0 single-lead records for research evaluation only."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from http.client import HTTPException
from urllib.request import urlopen
from urllib.error import HTTPError
import tempfile
import json
import time
import wfdb
from src.research import save

ROOT = Path(tempfile.gettempdir()) / "biovanta-icentia"
BASE = "icentia11k-continuous-ecg/1.0/"
HOSTS = ("https://physionet-open.s3.amazonaws.com/", "https://physionet.org/files/")
FILE = Path("configs/cpa.json")


def fetch(name, expected=None):
    dst = ROOT / name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            try:
                with urlopen(HOSTS[i % 2] + BASE + name, timeout=30) as f:
                    data = f.read()
                if not data or (expected and sha256(data).hexdigest() != expected):
                    raise ValueError("Invalid source " + name)
                dst.write_bytes(data)
                break
            except (HTTPException, OSError) as exc:
                if isinstance(exc, HTTPError) and exc.code == 404 and i % 2:
                    raise
                if i == 5:
                    raise
                time.sleep(1 + i)
    if expected and sha256(dst.read_bytes()).hexdigest() != expected:
        raise ValueError("Changed file " + name)
    return dst


def relative(k):
    return f"{k[:3]}/{k}/{k}_s00"


def count(i):
    k = f"p{i:05}"
    try:
        path = fetch(relative(k) + ".atr")
    except HTTPError as exc:
        if exc.code != 404:
            raise
        return k, None
    ann = wfdb.rdann(str(path.with_suffix("")), "atr")
    if set(ann.symbol) - set("NSVQ+"):
        raise ValueError("Unknown annotation")
    return k, {s: ann.symbol.count(s) for s in "NSVQ"}


def screen():
    with ThreadPoolExecutor(6) as pool:
        rows = {}
        for k, r in pool.map(count, range(240)):
            rows[k] = r
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    save(ROOT / "screen.json", rows)
    return rows


def manifest():
    return json.loads(FILE.read_text())["records"]


SUMS = "263912f4a96810b3369351f3f04e9d6cb40c9407374c79dad02cd2440bdf959a"


def select(rows):
    path = fetch("SHA256SUMS.txt", SUMS)
    with path.open() as stream:
        hashes = {}
        for line in stream:
            h, name = line.split()
            if name.startswith("p01/"):
                break
            if "_s00." in name:
                hashes[name] = h
    records = {}
    seen = set()
    for arm, lo in (("first", 0), ("second", 120)):
        keys = [f"p{i:05}" for i in range(lo, lo + 120) if rows[f"p{i:05}"]]
        for k in keys:
            name = relative(k) + ".atr"
            fetch(name, hashes[name])
        for symbol, size in (("S", 20), ("V", 6)):
            for k in sorted(keys, key=lambda k: (-rows[k][symbol], k)):
                sha = {e: hashes[relative(k) + "." + e] for e in ("dat", "hea", "atr")}
                if sha["dat"] in seen or rows[k][symbol] == 0:
                    continue
                seen.add(sha["dat"])
                records[k] = dict(arm=arm, stratum=symbol, counts=rows[k], hashes=sha)
                size -= 1
                if size == 0:
                    break
            if size:
                raise ValueError("Insufficient independent waveforms")
    return dict(screened=len(rows), missing=[k for k, r in rows.items() if not r], records=records)


def items():
    return [("icentia", k) for k in manifest()]


def download(k):
    for ext, h in manifest()[k]["hashes"].items():
        fetch(relative(k) + "." + ext, h)
    return k


if __name__ == "__main__":
    if not FILE.exists():
        local = ROOT / "screen.json"
        rows = json.loads(local.read_text()) if local.exists() else screen()
        save(FILE, select(rows))
    for arm in ("first", "second"):
        a = [r for r in manifest().values() if r["arm"] == arm]
        print(arm, len(a), sum(r["counts"]["S"] for r in a), sum(r["counts"]["V"] for r in a))
