"""Recreate the previous fixed peak list and gather retained S calls for paired scoring."""

import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.evaluate import protocols
from scripts.p_external import patient_map
from scripts.r_signals import blocks
from scripts.s_data import references
from scripts.s_select import counts
from scripts.verify_assets import digest, verify
from src import pipeline
from src.datasets import spec, acquire
from src.ns_rhythm import features, predict
from src.r_verify import confirm
from src.research import REPORT, RUN, save


def prepare(db):
    cfg = spec(db)
    acquire(db, offline=True)
    old = json.loads((REPORT / f"r-{db}.json").read_text())
    parent = old["freeze"]
    shape_path = RUN / "r-shape.json"
    if digest(shape_path) != parent["models"]["shape"]["sha256"]:
        raise ValueError("Unexpected peak verifier")
    model = json.loads(shape_path.read_text())
    records = protocols() if db == "mitdb" else cfg["records"]
    mapping = patient_map(records) if db == "edb" else {k: k for k in records}
    fresh = db == "ltdb"
    cache = Path((RUN / ("r-cache.txt" if fresh else "r-replay.txt")).read_text(encoding="utf-8"))
    rows = []
    totals = {}
    for key in records:
        path = str(Path(cfg["path"]) / key)
        header = wfdb.rdheader(path)
        ann = wfdb.rdann(path, "atr")
        idx = [i for i, s in enumerate(ann.symbol) if s in pipeline.AAMI_MAP]
        times = ann.sample[idx]
        labels = np.array(["NSVFQ".index(pipeline.AAMI_MAP[ann.symbol[i]]) for i in idx], int)
        intervals = blocks(header.sig_len, header.fs) if fresh else [(0, header.sig_len)]
        group = mapping[key]
        for i, (start, end) in enumerate(intervals):
            filename = f"{key}-{i}.npz" if fresh else f"{db}-{key}.npz"
            with np.load(cache / filename, allow_pickle=False) as data:
                if int(data["start"]) != start or int(data["end"]) != end:
                    raise ValueError("Block mismatch")
                values = dict(data)
            use = (times >= start) & ((times < end) | ((times == end) & (end == header.sig_len)))
            a = np.rint((times[use] - start) * 360.0 / header.fs).astype(int)
            pred = values["scores"].argmax(1)
            z = values["z"]
            risk = np.zeros(len(pred))
            ids = pred == 1
            if ids.any():
                risk[ids] = predict(model, z[ids])
            keep = ~confirm(pred, risk, None, z, parent["rules"], "S")
            y, missed = references(values["peaks"][values["index"][keep]], a, labels[use])
            cm = counts(y, pred[keep], missed)["full"]
            totals.setdefault(group, np.zeros_like(cm))
            totals[group] += cm
            select = ids & keep
            if select.any():
                rows.append(
                    (
                        features(values["f"], z)[select],
                        y[pred[keep] == 1],
                        np.repeat(group, select.sum()),
                    )
                )
    if totals.keys() != old["by_unit"].keys():
        raise ValueError("Subject mismatch")
    for group, cm in totals.items():
        np.testing.assert_array_equal(cm, old["by_unit"][group]["base-S"]["full"], err_msg=group)
    x, y, unit = [np.concatenate(col) for col in zip(*rows, strict=True)]
    file = RUN / f"ns-{db}.npz"
    np.savez(file, x=x, y=y, unit=unit)
    print(db, len(records), "records verified", flush=True)
    return hashlib.sha256(file.read_bytes()).hexdigest()


if __name__ == "__main__":
    verify()
    with threadpool_limits(1):
        save(RUN / "ns-replay.json", {db: prepare(db) for db in ("mitdb", "svdb", "edb", "ltdb")})
