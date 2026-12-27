"""Fetch minutes 30 through 60 of the same evaluation records as a temporal control."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from scripts.sp_fetch import FILE, DIRECTORY
from src.research import RUN, save

FOLDER = RUN / "peak-validation" / "hour"
MANIFEST = Path("configs/pv-followup.json")
LENGTH = 1800 * 128 * 4


def fetch(item):
    key, checks = item
    for ext in ("atr", "hea", "dat"):
        name = f"{key}.{ext}"
        data = (DIRECTORY / name).read_bytes()
        if sha256(data).hexdigest() != checks["prefix" if ext == "dat" else ext]:
            raise ValueError("Changed original prefix")
        if ext != "dat":
            (FOLDER / name).write_bytes(data)
    path = FOLDER / (key + ".dat")
    if path.exists():
        full = path.read_bytes()
    else:
        size = 2 * LENGTH
        url = f"https://physionet.org/files/ltafdb/1.0.0/{key}.dat"
        for attempt in range(4):
            try:
                request = Request(url, headers={"Range": f"bytes=0-{size - 1}"})
                with urlopen(request, timeout=60) as stream:
                    if stream.status == 206 and not stream.headers.get("Content-Range", "").startswith(
                        f"bytes 0-{size - 1}/"
                    ):
                        raise ValueError("Wrong range")
                    full = stream.read(size)
                    if len(full) != size:
                        raise ValueError("Short download")
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    if len(full) != 2 * LENGTH or full[:LENGTH] != data:
        raise ValueError("Incorrect alignment")
    if not path.exists():
        path.write_bytes(full)
    print(key, flush=True)
    return key, sha256(full).hexdigest()


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        result = dict(pool.map(fetch, json.loads(FILE.read_text()).items()))
    if MANIFEST.exists() and result != json.loads(MANIFEST.read_text()):
        raise ValueError("Changed temporal control")
    save(MANIFEST, result)
