"""Build candidate graphs from full expert F-positive EDB and Leipzig records."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import wfdb
from scripts.cp_cache import SOURCE, FILE, decode, signal_file, checksum
from scripts.cp_fetch import DB, acquire, fetch
from scripts.dc_study import signals
from scripts.ds_freeze import FILES
from scripts.mlf_freeze import events
from scripts.p_external import patient_map
from scripts.r_signals import blocks
from scripts.rs_full import segment
from scripts.rs_study import load
from scripts.s_data import references
from scripts.tcp_external import models
from scripts.verify_assets import digest
from src.change_review import pool
from src.datasets import spec, acquire as local
from src.graph_review import build
from src.pipeline import AAMI_MAP
from src.research import REPORT, save


def download():
    def verify(item):
        k, row = item
        for ext in ("hea", "atr"):
            fetch(DB, k + "." + ext, row["files"][ext])
        acquire(k, row, row["sha256"])

    with ThreadPoolExecutor(4) as executor:
        list(executor.map(verify, [(k, r) for k, r in json.loads(FILE.read_text()).items() if r["n_f"]]))


def recordings(db):
    if db == "edb":
        local(db, offline=True)
        cfg = spec(db)
        groups = patient_map(cfg["records"])
        for k, unit in groups.items():
            path = str(Path(cfg["path"]) / k)
            ann = wfdb.rdann(path, "atr")
            if "F" in ann.symbol:
                r = wfdb.rdrecord(path)
                yield k, unit, r.p_signal, r.fs, ann
    else:
        for k, row in json.loads(FILE.read_text()).items():
            if not row["n_f"]:
                continue
            yield leipzig_record(k, row)


def leipzig_record(k, row):
    path = SOURCE / k
    for ext in ("atr", "hea"):
        if checksum(path.with_suffix("." + ext)) != row["files"][ext]:
            raise ValueError("Changed metadata")
    if checksum(signal_file(k)) != row["files"]["dat"]:
        raise ValueError("Changed signal")
    h = wfdb.rdheader(str(path))
    ann = wfdb.rdann(str(path), "atr")
    if row["end"] != h.sig_len or ann.symbol.count("F") != row["n_f"]:
        raise ValueError("Incomplete Leipzig record")
    return k, k, decode(signal_file(k), h, h.sig_len), h.fs, ann


def prepare(signal, fs, ann, bundle, nets):
    mapping = AAMI_MAP | {"b": "Q", "X": "Q"}
    keep = [i for i, s in enumerate(ann.symbol) if s in mapping]
    times = ann.sample[keep]
    labels = np.array(["NSVFQ".index(mapping[ann.symbol[i]]) for i in keep], int)
    parts = []
    missed = np.zeros(4, int)
    for lo, hi in blocks(len(signal), fs):
        data, peaks = segment(*signal[lo:hi].T, fs, bundle)
        s, w, z = signals(data["b"], data["x"], nets)
        mask = (times >= lo) & ((times < hi) | ((hi == len(signal)) & (times == hi)))
        y, m = references(peaks, np.rint((times[mask] - lo) * 360 / fs).astype(int), labels[mask])
        missed += m
        parts.append((data["base"], s, w, z, y))
    base, s, w, z, y = [np.concatenate(a) for a in zip(*parts, strict=True)]
    cm = events(y, base, missed)
    np.testing.assert_array_equal(cm[:4].sum(1), np.bincount(labels, minlength=5)[:4])
    g = build(base, w, pool(base, s, w, z))
    ids = g["ids"]
    meta = dict(
        events=len(base),
        cm=cm,
        pool=dict(ids=ids[g["seed"]], base=base[ids[g["seed"]]]),
        answers=y[ids[g["seed"]]],
    )
    return meta, dict(g, answers=y[ids])


def study(db):
    bundle, nets = models(), load()[1]
    records, arrays = {}, {}
    for k, unit, signal, fs, ann in recordings(db):
        if unit in records:
            raise ValueError("Repeated patient")
        meta, g = prepare(signal, fs, ann, bundle, nets)
        records[unit] = dict(meta, record=k)
        arrays.update({unit + "_" + name: v for name, v in g.items()})
        print(db, k, meta["events"], flush=True)
    archive(db, records, arrays)


def archive(db, records, arrays):
    if len(records) != {"edb": 14, "leipzig": 10}[db]:
        raise ValueError("Incomplete cohort")
    file = REPORT / f"ds-{db}.npz"
    np.savez_compressed(file, **arrays)
    save(
        REPORT / f"ds-{db}.json",
        dict(source=digest(FILES[db]), sha256=sha256(file.read_bytes()).hexdigest(), records=records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", choices=(*FILES, "download"))
    db = parser.parse_args().db
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if db == "download":
            download()
        else:
            study(db)
