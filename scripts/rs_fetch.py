"""Reserve consecutive unused Long Term AF identifiers for workload testing."""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from urllib.request import Request, urlopen
import time
from scripts.tcp_fetch import FILE, EXTRA
from scripts.mlf_data import ROOT, fetch
from scripts.mlf_data import manifest
from src.datasets import spec
from src.research import save

FILE_NEW = Path("configs/residual-ltafdb.json")


def used():
    return (
        set(spec("ltafdb")["records"])
        | set(json.loads(FILE.read_text())["ltafdb"])
        | set(json.loads(EXTRA.read_text())["ltafdb"])
    )


DIRECTORY = ROOT / "residual-prefix"


def prefix(item):
    key, checks = item
    for ext in ("hea", "atr"):
        name = f"{key}.{ext}"
        (DIRECTORY / name).write_bytes(fetch("ltafdb", name, checks[ext]).read_bytes())
    # Two signed 16-bit channels at 128 Hz. Retain the requested interval only.
    name = key + ".dat"
    size = 1800 * 128 * 4
    full = ROOT / "ltafdb" / name
    if full.exists() and sha256(full.read_bytes()).hexdigest() == checks["dat"]:
        raw = full.read_bytes()[:size]
    else:
        request = Request(
            f"https://physionet.org/files/ltafdb/1.0.0/{name}", headers={"Range": f"bytes=0-{size - 1}"}
        )
        for attempt in range(4):
            try:
                with urlopen(request, timeout=60) as stream:
                    if stream.status == 206 and not stream.headers.get("Content-Range", "").startswith(
                        f"bytes 0-{size - 1}/"
                    ):
                        raise ValueError("Invalid byte range")
                    raw = stream.read(size)
                    if len(raw) != size:
                        raise ValueError("Truncated recording")
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    (DIRECTORY / name).write_bytes(raw)
    checks["prefix"] = sha256(raw).hexdigest()
    print(key, len(raw), flush=True)


if __name__ == "__main__":
    hashes = manifest("ltafdb")
    keys = sorted(k[:-4] for k in hashes if k.endswith(".atr") and "/" not in k and k[:-4] not in used())
    if len(keys) != 44:
        raise ValueError("Changed unused records")
    records = {k: {ext: hashes[k + "." + ext] for ext in ("hea", "atr", "dat")} for k in keys[:16]}
    DIRECTORY.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(prefix, records.items()))
    if FILE_NEW.exists() and json.loads(FILE_NEW.read_text()) != records:
        raise ValueError("Source drift")
    save(FILE_NEW, records)
