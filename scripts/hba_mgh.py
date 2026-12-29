"""Select independent MGH/MF recordings by published reference counts before model evaluation."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen
import wfdb
from src.research import save

ROOT = Path(tempfile.gettempdir()) / "biovanta-mghdb"
FILE = Path("configs/hba-mgh.json")
MANIFEST = "465c93e34c69db1213822625f3c854c4c52c03dac0156e3ec89e9da3f0409705"
SOURCES = (
    "https://physionet.org/files/mghdb/1.0.0/",
    "https://physionet-open.s3.amazonaws.com/mghdb/1.0.0/",
)


def acquire(name, expected):
    ROOT.mkdir(exist_ok=True)
    file = ROOT / name
    if file.exists():
        if sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch {name}")
        return file
    for url in SOURCES:
        try:
            with urlopen(url + name, timeout=55 if name.endswith(".dat") else 14) as stream:
                data = stream.read()
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch {name}")
            file.write_bytes(data)
            return file
        except (OSError, ValueError) as exc:
            last = exc
    raise RuntimeError(f"Unable to obtain {name}: {last}")


def select():
    path = acquire("SHA256SUMS.txt", MANIFEST)
    hashes = {name: digest for digest, name in (r.split() for r in path.read_text().splitlines())}
    keys = sorted(k[:-4] for k in hashes if k.endswith(".ari") and k.startswith("mgh"))

    def screen(key):
        try:
            acquire(key + ".ari", hashes[key + ".ari"])
            a = wfdb.rdann(str(ROOT / key), "ari")
            return key, dict(s=a.symbol.count("S"), v=a.symbol.count("V"), j=a.symbol.count("J"))
        except (RuntimeError, ValueError) as exc:
            print(key, exc, flush=True)
            return key, None

    with ThreadPoolExecutor(8) as pool:
        rows = dict(pool.map(screen, keys))
    valid = [k for k in keys if rows[k] is not None]
    by_s = sorted(valid, key=lambda k: (-rows[k]["s"], k))
    by_v = sorted(set(valid) - set(by_s[:30]), key=lambda k: (-rows[k]["v"], k))
    chosen = {
        k: dict(
            **rows[k],
            sample="S" if k in by_s[:30] else "V",
            hashes={ext: hashes[k + "." + ext] for ext in ("hea", "dat", "ari")},
        )
        for k in by_s[:30] + by_v[:10]
    }
    return dict(screened=len(valid), missing=sorted(set(keys) - set(valid)), records=chosen)


def download(item):
    key, row = item
    try:
        for ext, sha in row["hashes"].items():
            acquire(key + "." + ext, sha)
        print(key, row["s"], row["v"], flush=True)
        return True
    except RuntimeError as exc:
        print(exc, flush=True)
        return False


if __name__ == "__main__":
    cfg = json.loads(FILE.read_text()) if FILE.exists() else select()
    save(FILE, cfg)
    print("screened", cfg["screened"], "missing", cfg["missing"], flush=True)
    with ThreadPoolExecutor(5) as pool:
        ok = list(pool.map(download, cfg["records"].items()))
    if not all(ok):
        raise RuntimeError("Incomplete external sample")
