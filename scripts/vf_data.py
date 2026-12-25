"""Assemble retained S calls before scoring any multiclass policy."""

import tempfile
import hashlib
import json
from pathlib import Path
import numpy as np
import wfdb
from threadpoolctl import threadpool_limits

from scripts.evaluate import protocols
from scripts.ns_inference import load
from scripts.p_external import patient_map
from scripts.r_signals import inputs, blocks
from scripts.s_data import references
from scripts.s_select import counts
from scripts.verify_assets import digest
from src import portable, pipeline
from src.datasets import spec
from src.ns_rhythm import predict
from src.r_verify import confirm
from src.research import REPORT, RUN, save
from src.vf_guard import design

HOURS = 6


def retained(values, freeze, models):
    pred = values["scores"].argmax(1)
    z = values["z"]
    risk = np.zeros(len(pred))
    ids = pred == 1
    if ids.any():
        risk[ids] = predict(models["shape"], z[ids])
    keep = ~confirm(pred, risk, None, z, {"S": freeze["rule"]}, "S")
    return pred, keep


def historical(db, freeze, models):
    checks = json.loads((RUN / "ns-replay.json").read_text())
    path = RUN / f"ns-{db}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != checks[db]:
        raise ValueError("Changed paired replay")
    with np.load(path) as old:
        x, y, unit = old["x"], old["y"], old["unit"]
    cfg = spec(db)
    long = db == "ltdb"
    cache = Path((RUN / ("r-cache.txt" if long else "r-replay.txt")).read_text(encoding="utf-8"))
    records = protocols() if db == "mitdb" else cfg["records"]
    groups = patient_map(records) if db == "edb" else {k: k for k in records}
    rows = []
    offset = 0
    for key in records:
        n = 1
        if long:
            hdr = wfdb.rdheader(str(Path(cfg["path"]) / key))
            n = len(blocks(hdr.sig_len, hdr.fs))
        for i in range(n):
            file = f"{key}-{i}.npz" if long else f"{db}-{key}.npz"
            with np.load(cache / file) as values:
                pred, keep = retained(values, freeze, models)
                sel = (pred == 1) & keep
                if not sel.any():
                    continue
                new = design(values["f"], values["z"])[sel]
            ids = slice(offset, offset + len(new))
            np.testing.assert_array_equal(x[ids], new[:, :133])
            if not (unit[ids] == groups[key]).all():
                raise ValueError("Group changed")
            rows.append(new)
            offset += len(new)
    if offset != len(y):
        raise ValueError("Missing retained calls")
    prior = json.loads((REPORT / f"r-{db}.json").read_text())
    keys = list(prior["by_unit"])
    before = np.array([prior["by_unit"][key]["base-S"]["full"] for key in keys])
    return dict(x=np.concatenate(rows), y=y, unit=unit, keys=keys, before=before)


def verified_prefixes(cfg, target):
    """Stage exact six-hour prefixes for WFDB from full or partial PhysioNet downloads."""
    root = Path(cfg["path"])
    prefixes = json.loads(Path("configs/ltafdb-6h.json").read_text())
    for key in cfg["records"]:
        for suffix in (".hea", ".atr", ".dat"):
            name = key + suffix
            path = root / name
            if suffix == ".dat":
                if not path.exists():
                    path = root / (name + ".6h")
                with path.open("rb") as stream:
                    raw = stream.read(cfg["fs"] * HOURS * 3600 * 4)
                expected = prefixes[key]
            else:
                raw = path.read_bytes()
                expected = cfg["sha256"][name]
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Changed evaluation input {name}")
            (target / name).write_bytes(raw)


def fresh(freeze, models):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        verified_prefixes(spec("ltafdb"), root)
        return external_blocks(freeze, models, root)


def external_blocks(freeze, models, root):
    db = "ltafdb"
    cfg = spec(db)
    fs = cfg["fs"]
    width = 3600 * fs
    baseline = pipeline.load_model()
    rows = []
    keys = cfg["records"]
    cms = np.zeros((len(keys), 2, 5, 5), int)
    for j, key in enumerate(keys):
        path = str(root / key)
        ann = wfdb.rdann(path, "atr")
        idx = [i for i, s in enumerate(ann.symbol) if s in pipeline.AAMI_MAP]
        times = ann.sample[idx]
        labels = np.array(["NSVFQ".index(pipeline.AAMI_MAP[ann.symbol[i]]) for i in idx], int)
        for i in range(HOURS):
            start, end = i * width, (i + 1) * width
            r = wfdb.rdrecord(path, sampfrom=start, sampto=end, channels=[0])
            if r.fs != fs or r.sig_len != width:
                raise ValueError("Incomplete external recording")
            signal = portable.sanitize_signal(r.p_signal[:, 0], fs)
            values = inputs(portable.to_360hz(signal, fs), baseline)
            pred, keep = retained(values, freeze, models)
            use = (times >= start) & (times < end)
            a = np.rint((times[use] - start) * 360.0 / fs).astype(int)
            for k, mask in enumerate((np.ones_like(keep), keep)):
                y, missed = references(values["peaks"][values["index"][mask]], a, labels[use])
                cms[j, k] += counts(y, pred[mask], missed)["full"]
            sel = keep & (pred == 1)
            if sel.any():
                rows.append(
                    (
                        design(values["f"], values["z"])[sel],
                        y[pred[keep] == 1],
                        np.repeat(key, sel.sum()),
                    )
                )
        print("Prepared", key, flush=True)
    x, y, unit = [np.concatenate(col) for col in zip(*rows, strict=True)]
    return dict(x=x, y=y, unit=unit, keys=keys, before=cms[:, 1], raw=cms[:, 0])


def prepare(db):
    freeze, models = load()
    bundle = fresh(freeze, models) if db == "ltafdb" else historical(db, freeze, models)
    file = RUN / f"vf-{db}.npz"
    np.savez(file, **bundle)
    save(
        RUN / f"vf-{db}.json",
        dict(
            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            parent=digest(REPORT / "ns-frozen.json"),
        ),
    )
    print(db, "verified", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=["mitdb", "svdb", "edb", "ltdb", "ltafdb"])
    with threadpool_limits(1):
        for db in parser.parse_args().datasets:
            prepare(db)
