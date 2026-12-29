"""Prepare the second MGH/MF sample with the same two-lead waveform pipeline."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import shutil
import tempfile
import time
import numpy as np
import wfdb
from scripts.sme_mgh import manifest, ROOT, acquire
from scripts.hba_external import leads
from scripts.hba_cache import store, cache, group
from scripts.tcr_tail import grid
from scripts.s_data import references
from src.portable import sanitize_signal
from src.pipeline import AAMI_MAP
from src.research import save

SCREEN = Path("configs/sme-channels.json")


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


def waveform(key, channels):
    path = ROOT / key
    header = wfdb.rdheader(str(path))
    if header.sig_len:
        return wfdb.rdrecord(str(path), channels=channels).p_signal
    # mgh127 reports zero frames. Eight packed 12-bit samples occupy 12 bytes.
    frames, remainder = divmod(path.with_suffix(".dat").stat().st_size, 12)
    if key != "mgh127" or header.fmt != ["212"] * 8 or remainder or not frames:
        raise ValueError("Invalid packed waveform length")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / key
        lines = path.with_suffix(".hea").read_text().splitlines()
        lines[0] = lines[0].rsplit(" ", 1)[0] + " " + str(frames)
        local.with_suffix(".hea").write_text("\n".join(lines) + "\n")
        shutil.copyfile(path.with_suffix(".dat"), local.with_suffix(".dat"))
        raw = wfdb.rdrecord(str(local), channels=channels, physical=False)
        checksums = raw.d_signal.sum(0, dtype=np.int64) % 65536
        np.testing.assert_array_equal(checksums, np.asarray(header.checksum)[channels] % 65536)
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
    raw = waveform(key, channels)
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
    print(key, channels, len(a["p"]), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    jobs = list(manifest())
    rows = {}
    futures = []
    deadline = time.monotonic() + 1200
    with ProcessPoolExecutor(4) as pool:
        while jobs:
            for k in jobs.copy():
                if args.wait and not (ROOT / (k + ".dat")).exists():
                    continue
                channels = screen(k)
                rows[k] = channels
                item = ("mghdb", k)
                if channels and not (args.resume and cache(*item).exists()):
                    futures.append(pool.submit(build, item))
                jobs.remove(k)
            if time.monotonic() > deadline:
                raise RuntimeError(jobs)
            if jobs:
                time.sleep(3)
        if SCREEN.exists() and json.loads(SCREEN.read_text()) != rows:
            raise ValueError("Changed channels")
        save(SCREEN, {k: rows[k] for k in manifest()})
        for f in futures:
            f.result()
