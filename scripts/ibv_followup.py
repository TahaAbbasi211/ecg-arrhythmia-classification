"""Evaluate the frozen review pipeline on a second segment per screening participant."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
import wfdb
from scripts.ibv_data import selection, verify, prior, fetch, relative, SUMS
from scripts.vq_data import burden
from scripts.cpa_quality import centers
from scripts.ibv_review import review, LABELS
from scripts.ibv_replay import sources as replay
from scripts.rsn_metrics import measure
from scripts.lpr_audit import labels
from scripts.verify_assets import digest
from src.portable import sanitize_signal
from src.research import REPORT, save

FILE = Path("configs/ibv-followup.json")


def name(k, num):
    return relative(k)[:-2] + f"{num:02d}"


def count(item):
    key, hashes = item
    path = fetch(key + ".atr", hashes["atr"])
    return burden(wfdb.rdann(str(path.with_suffix("")), "atr"))


def reserve():
    data = selection()
    verify(data)
    pool = {name(k, i): {} for k in data["records"] for i in range(1, 5)}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, fn = line.split()
            stem, _, ext = fn.rpartition(".")
            if stem in pool and ext in ("atr", "dat", "hea"):
                pool[stem][ext] = h
    used = {r["dat"] for r in (prior() | data["records"]).values()}
    pool = {k: v for k, v in pool.items() if len(v) == 3 and v["dat"] not in used}
    with ThreadPoolExecutor(16) as io:
        counts = dict(zip(pool, io.map(count, pool.items()), strict=True))
    records = {}
    for k in sorted(data["records"]):
        keys = [
            name(k, i) for i in range(1, 5) if name(k, i) in pool and pool[name(k, i)]["dat"] not in used
        ]
        if keys:
            key = min(keys, key=lambda s: (-counts[s]["pattern"], -counts[s]["V"], s))
            records[k] = dict(segment=key, hashes=pool[key])
            used.add(pool[key]["dat"])
    return dict(records=records, counts=counts)


def download(item):
    k, r = item
    for ext, h in r["hashes"].items():
        fetch(r["segment"] + "." + ext, h)
    return k


def waveform(r):
    path = fetch(r["segment"] + ".hea", r["hashes"]["hea"])
    raw = wfdb.rdrecord(str(path.with_suffix("")))
    if raw.fs != 250 or raw.n_sig != 1:
        raise ValueError("Unexpected input")
    return sanitize_signal(raw.p_signal[:, 0], raw.fs), raw.fs


def screen(r):
    x, fs = waveform(r)
    n = len(centers(x, fs))
    return dict(raw=n, samples=len(x), fs=int(fs), sparse=bool(n * 60 * fs < len(x) * 10))


def evaluate(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    torch.set_num_threads(1)
    x, fs = waveform(r)
    with threadpool_limits(1):
        rows = list(review(x, fs, "icentia-" + k))
    path = fetch(r["segment"] + ".atr", r["hashes"]["atr"])
    ann = wfdb.rdann(str(path.with_suffix("")), "atr")
    keep = np.flatnonzero(np.asarray(ann.symbol) != "+")
    t = np.rint(ann.sample[keep] * 360 / fs).astype(int)
    y = np.array(["NSVFQ".index(ann.symbol[i]) for i in keep], int)
    p = np.asarray([r[0] for r in rows], int)
    before, after = [np.array([LABELS.index(row[j]) for row in rows], int) for j in (1, -1)]
    changed = before != after
    if (changed & ((before != 1) | (after != 2))).any():
        raise ValueError("Unexpected label change")
    result = dict(
        peaks=len(p),
        calls=int((before == 1).sum()),
        eligible=sum(bool(row[-3]) for row in rows),
        events=[],
    )
    refs = []
    for tol in (36, 54):
        refs.append(labels(p, t, y, tol))
        result[str(tol)] = {
            n: measure(p, t, y, tol, pred)["cm"]
            for n, pred in (("previous", before), ("adaptive", after))
        }
    for i in np.flatnonzero(changed | ((before == 1) & ((refs[0] == 2) | (refs[1] == 2)))):
        result["events"].append(
            dict(peak=int(p[i]), reference=[int(v[i]) for v in refs], changed=bool(changed[i]))
        )
    return result


def sources():
    return replay() | {
        f.as_posix(): digest(f)
        for f in (
            FILE,
            Path("scripts/ibv_followup.py"),
            Path("configs/ibv.json"),
            REPORT / "ibv-results.json",
        )
    }


if __name__ == "__main__":
    data = json.loads(FILE.read_text()) if FILE.exists() else reserve()
    save(FILE, data)
    records = data["records"]
    print("Selected", len(records), flush=True)
    jobs = {}
    with ThreadPoolExecutor(14) as io, ProcessPoolExecutor(3) as cpu:
        for k in io.map(download, records.items()):
            jobs[k] = cpu.submit(screen, records[k])
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(FILE, data)
    keys = [k for k, r in data["yield"].items() if r["sparse"]]
    print("Eligible", len(keys), flush=True)
    out = {}
    with ProcessPoolExecutor(3) as pool:
        for k, row in zip(keys, pool.map(evaluate, [(k, records[k]) for k in keys]), strict=True):
            out[k] = row
            print(k, row["calls"], row["events"], flush=True)
    save(REPORT / "ibv-followup.json", dict(sources=sources(), records=out))
