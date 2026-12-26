"""Rebuild detector blocks and the fixed five-way baseline. No sequence model is used here."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.evaluate import protocols
from scripts.fusion_replay import windows
from scripts.p_external import patient_map
from scripts.r_signals import blocks
from scripts.s_data import references
from scripts.s_select import counts
from scripts.verify_assets import digest
from scripts.vf_policy import load
from scripts.vf_data import HOURS
from src import batch, pipeline
from src.datasets import spec, acquire
from src.fusion import qrs_features
from src.research import REPORT, RUN, save
from src.vf_guard import design


def prepare(db):
    cfg = spec(db)
    if db != "ltafdb":
        acquire(db, offline=True)
    records = protocols() if db == "mitdb" else cfg["records"]
    groups = patient_map(records) if db == "edb" else {k: k for k in records}
    cache = (
        RUN / "fusion-af"
        if db == "ltafdb"
        else Path((RUN / ("r-cache.txt" if db == "ltdb" else "r-replay.txt")).read_text())
    )
    root = Path(tempfile.mkdtemp(prefix="biovanta-vft-"))
    _, model, _, _ = load()
    index = []
    raw = {}
    for j, key in enumerate(records):
        path = str(Path(cfg["path"]) / key)
        header = wfdb.rdheader(path)
        ann = wfdb.rdann(path, "atr")
        idx = [i for i, s in enumerate(ann.symbol) if s in pipeline.AAMI_MAP]
        times = ann.sample[idx]
        labels = np.array(["NSVFQ".index(pipeline.AAMI_MAP[ann.symbol[i]]) for i in idx], int)
        intervals = [(0, header.sig_len)]
        if db == "ltdb":
            intervals = blocks(header.sig_len, header.fs)
        if db == "ltafdb":
            w = 3600 * header.fs
            intervals = [(i * w, (i + 1) * w) for i in range(HOURS)]
        group = groups[key]
        for i, (start, end) in enumerate(intervals):
            name = f"{key}-{i}.npz" if db in ("ltdb", "ltafdb") else f"{db}-{key}.npz"
            with np.load(cache / name) as data:
                v = dict(data)
            if int(v["start"]) != start or int(v["end"]) != end:
                raise ValueError("Block mismatch")
            b = windows(path, db, start, end, v)
            x = qrs_features(b, v["z"])
            vf = batch.predict(model, design(v["f"], v["z"]))[:, :5]
            centers = v["peaks"][v["index"]]
            use = (times >= start) & ((times < end) | ((times == end) & (end == header.sig_len)))
            a = np.rint((times[use] - start) * 360.0 / header.fs).astype(int)
            y, missed = references(centers, a, labels[use])
            cm = counts(y, v["scores"].argmax(1), missed)["full"]
            raw.setdefault(group, np.zeros_like(cm))
            raw[group] += cm
            dest = root / name
            np.savez(dest, beats=b, features=x, vf=vf, y=y, missed=missed)
            index.append(
                dict(group=group, file=name, sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
            )
        if j % 10 == 0 or db in ("ltdb", "ltafdb"):
            print(db, j + 1, key, flush=True)
    if db == "ltafdb":
        old = json.loads((REPORT / "vf-ltafdb.json").read_text())
        previous = dict(zip(old["keys"], old["production_by_record"], strict=True))
    else:
        source = json.loads((REPORT / f"r-{db}.json").read_text())
        previous = {k: v["base-none"]["full"] for k, v in source["by_unit"].items()}
    if raw.keys() != previous.keys():
        raise ValueError("Incomplete groups")
    for group, cm in raw.items():
        np.testing.assert_array_equal(cm, previous[group])
    save(
        RUN / f"vft-{db}-index.json",
        dict(root=str(root), blocks=index, parent=digest(REPORT / "vf-frozen.json")),
    )
    print(db, "verified", len(index), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", choices=["mitdb", "svdb", "edb", "ltdb", "ltafdb"])
    with threadpool_limits(1):
        prepare(parser.parse_args().db)
