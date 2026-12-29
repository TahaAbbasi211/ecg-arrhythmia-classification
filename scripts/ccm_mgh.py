"""Reserve the third sample of unseen MGH/MF records by published S and V counts before scoring."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from http.client import HTTPException
from scripts.sme_mgh import manifest as second
import wfdb
from scripts.hba_mgh import FILE as FIRST, ROOT, MANIFEST, acquire, download
from src.research import save

FILE = Path("configs/ccm-mgh.json")


def select():
    path = acquire("SHA256SUMS.txt", MANIFEST)
    hashes = {name: digest for digest, name in (r.split() for r in path.read_text().splitlines())}
    previous = set(json.loads(FIRST.read_text())["records"]) | set(second()) | {"mgh001"}
    seen = {hashes[k + ".dat"] for k in previous}
    counts = {}
    for name in sorted(hashes):
        if not name.startswith("mgh") or not name.endswith(".ari"):
            continue
        key = name[:-4]
        if hashes[key + ".dat"] in seen:
            continue
        acquire(name, hashes[name])
        symbols = wfdb.rdann(str(ROOT / key), "ari").symbol
        counts[key] = dict(
            s=sum(symbols.count(c) for c in "SAaJ"),
            v=sum(symbols.count(c) for c in "VE"),
            j=symbols.count("J"),
        )
    records = {}
    for arm, size in (("s", 32), ("v", 8)):
        for k in sorted(counts, key=lambda k: (-counts[k][arm], k)):
            sha = hashes[k + ".dat"]
            if sha in seen:
                continue
            seen.add(sha)
            records[k] = dict(
                **counts[k],
                sample=arm.upper(),
                hashes={ext: hashes[k + "." + ext] for ext in ("hea", "dat", "ari")},
            )
            size -= 1
            if not size:
                break
        if size:
            raise ValueError("Insufficient independent waveforms")
    return dict(screened=len(counts), records=records)


def manifest():
    return json.loads(FILE.read_text())["records"]


def verified_download(item):
    for _ in range(3):
        try:
            if download(item):
                return True
        except HTTPException as e:
            print(item[0], e, flush=True)
    return False


if __name__ == "__main__":
    if not FILE.exists():
        save(FILE, select())
    with ThreadPoolExecutor(7) as pool:
        ok = list(pool.map(verified_download, manifest().items()))
    if not all(ok):
        raise RuntimeError("Incomplete external sample")
