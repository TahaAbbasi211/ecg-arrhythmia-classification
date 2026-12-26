"""Inventory expert annotations, then fetch the complete F-positive records and control prefixes."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

import wfdb
from scripts.mlf_data import ROOT, manifest, fetch
from src.research import save

DB = "leipzig-heart-center-ecg"
SOURCE = ROOT / DB
FILE = Path("configs/conformal-leipzig.json")


def inventory():
    hashes = manifest(DB)
    keys = fetch(DB, "RECORDS", hashes["RECORDS"]).read_text().split()
    if len(set(keys)) != len(keys) or len(keys) != 39:
        raise ValueError("Unexpected Leipzig cohort")

    def inspect(k):
        for suffix in (".hea", ".atr"):
            fetch(DB, k + suffix, hashes[k + suffix])
        h = wfdb.rdheader(str(SOURCE / k))
        ann = wfdb.rdann(str(SOURCE / k), "atr")
        if set(h.fmt) != {"24"} or h.fs != 977 or h.sig_name[1] != "II" or "V1" not in h.sig_name:
            raise ValueError("Unexpected signal format " + k)
        f = ann.symbol.count("F")
        end = h.sig_len if f else min(h.sig_len, 180 * h.fs)
        return dict(
            n_f=f,
            end=end,
            bytes=end * h.n_sig * 3,
            total=h.sig_len * h.n_sig * 3,
            files={ext: hashes[k + "." + ext] for ext in ("atr", "hea", "dat")},
        )

    with ThreadPoolExecutor(5) as pool:
        return dict(zip(keys, pool.map(inspect, keys), strict=True))


def signal_file(k):
    return SOURCE / (k + ".segment")


def checksum(file):
    with file.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def acquire(k, row, expected=None):
    target = signal_file(k)
    full = row["bytes"] == row["total"]
    expected = row["files"]["dat"] if full else expected
    if target.exists():
        digest = checksum(target)
        if target.stat().st_size != row["bytes"] or (expected and digest != expected):
            raise ValueError("Changed cached signal " + k)
        return digest
    temp = target.with_suffix(".part")
    size = row["bytes"]
    for attempt in range(10):
        try:
            start = temp.stat().st_size if temp.exists() and temp.stat().st_size < size else 0
            headers = {"Range": f"bytes={start}-{size - 1}"}
            request = Request(f"https://physionet.org/files/{DB}/1.0.0/{k}.dat", headers=headers)
            with urlopen(request, timeout=180) as response:
                if response.status == 200:
                    start = 0
                if (
                    response.status == 206
                    and response.headers.get("Content-Range")
                    != f"bytes {start}-{size - 1}/{row['total']}"
                ):
                    raise OSError("Wrong byte range")
                remaining = size - start
                with temp.open("ab" if start else "wb") as stream:
                    while remaining:
                        data = response.read(min(remaining, 1024 * 1024))
                        if not data:
                            raise OSError("Short response")
                        stream.write(data)
                        remaining -= len(data)
            digest = checksum(temp)
            if expected and digest != expected:
                raise ValueError("Checksum mismatch " + k)
            temp.replace(target)
            print(k, size, flush=True)
            return digest
        except OSError as exc:
            print(k, attempt, exc, flush=True)
            if attempt == 9:
                raise
            time.sleep(min(10, 2**attempt))


def prepare():
    rows = inventory()
    old = json.loads(FILE.read_text()) if FILE.exists() else {}
    if old and rows != {k: {a: b for a, b in v.items() if a != "sha256"} for k, v in old.items()}:
        raise ValueError("Source manifest changed")
    keys = sorted(rows, key=lambda k: -rows[k]["bytes"])
    with ThreadPoolExecutor(5) as pool:
        jobs = {k: pool.submit(acquire, k, rows[k], old.get(k, {}).get("sha256")) for k in keys}
        for k, job in jobs.items():
            rows[k]["sha256"] = job.result()
    save(FILE, rows)


if __name__ == "__main__":
    prepare()
