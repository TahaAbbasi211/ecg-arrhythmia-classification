"""Reserve the fourth sample of unseen MGH/MF records by published S and V counts before scoring."""

from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scripts.ccm_mgh import manifest as third, verified_download
from scripts.sme_mgh import manifest as second
import wfdb
from scripts.hba_mgh import FILE as FIRST, ROOT, MANIFEST, acquire
from scripts.hba_external import leads
from scripts.sme_external import waveform
from scripts.sme_cache import build as previous_layer, cache as prepared
from scripts.hba_cache import store, cache, group
from scripts.tcr_tail import grid
from scripts.s_data import references
from src.portable import sanitize_signal
from src.pipeline import AAMI_MAP
from src.research import save
import numpy as np

FILE = Path("configs/ccm-repeat.json")


def select():
    path = acquire("SHA256SUMS.txt", MANIFEST)
    hashes = {name: digest for digest, name in (r.split() for r in path.read_text().splitlines())}
    previous = set(json.loads(FIRST.read_text())["records"]) | set(second()) | set(third()) | {"mgh001"}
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
    for arm, size in (("s", 24), ("v", 6)):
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


SCREEN = Path("configs/ccm-repeat-channels.json")


def eligible():
    rows = json.loads(SCREEN.read_text())
    if set(rows) != set(manifest()):
        raise ValueError("Missing channel screening")
    return [("mghdb", k) for k, v in rows.items() if v]


def screen(key):
    acquire(key + ".hea", manifest()[key]["hashes"]["hea"])
    header = wfdb.rdheader(str(ROOT / key))
    if header.fs != 360:
        raise ValueError("Unexpected sample rate")
    try:
        return leads(header.sig_name)
    except ValueError:
        print(key, header.sig_name[:3], flush=True)
        return []


def load_signal(key, channels):
    if key != "mgh061":
        return waveform(key, channels)
    # Its original header specifies a start time but reports zero frames.
    path = ROOT / key
    header = wfdb.rdheader(str(path))
    count, remainder = divmod(path.with_suffix(".dat").stat().st_size, 12)
    if header.sig_len != 0 or header.fmt != ["212"] * 8 or remainder or not count:
        raise ValueError("Unexpected packed header")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / key
        lines = path.with_suffix(".hea").read_text().splitlines()
        fields = lines[0].split()
        fields[3] = str(count)
        lines[0] = " ".join(fields)
        local.with_suffix(".hea").write_text("\n".join(lines) + "\n")
        shutil.copyfile(path.with_suffix(".dat"), local.with_suffix(".dat"))
        raw = wfdb.rdrecord(str(local), channels=channels, physical=False)
        checksum = raw.d_signal.sum(0, dtype=np.int64) % 65536
        np.testing.assert_array_equal(checksum, np.asarray(header.checksum)[channels] % 65536)
        return raw.dac()


def build(item):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    _, key = item
    for ext, sha in manifest()[key]["hashes"].items():
        acquire(key + "." + ext, sha)
    path = str(ROOT / key)
    channels = screen(key)
    raw = load_signal(key, channels)
    signal = np.column_stack([sanitize_signal(channel, 360) for channel in raw.T])
    with threadpool_limits(1):
        a = grid(signal, 360, group(item))
    ann = wfdb.rdann(path, "ari")
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP], int)
    times = ann.sample[ids].astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    y, _ = references(a["p"], times, labels)
    a.update(y=y, times=times, labels=labels)
    store(item, a)
    previous_layer(item)
    print(key, channels, len(a["p"]), flush=True)


def process(pair):
    key, record = pair
    if not verified_download(pair):
        raise RuntimeError(key)
    channels = screen(key)
    return key, channels


if __name__ == "__main__":
    if not FILE.exists():
        save(FILE, select())
    rows = {}
    jobs = []
    with ThreadPoolExecutor(7) as fetch, ProcessPoolExecutor(3) as pool:
        for k, channels in fetch.map(process, manifest().items()):
            rows[k] = channels
            item = ("mghdb", k)
            if channels and not (cache(*item).exists() and prepared(*item).exists()):
                jobs.append(pool.submit(build, item))
        if SCREEN.exists() and json.loads(SCREEN.read_text()) != rows:
            raise ValueError("Changed follow-up sample")
        save(SCREEN, rows)
        for job in jobs:
            job.result()
