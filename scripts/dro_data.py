"""Cache synchronized features and check patient totals against the frozen replays."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import wfdb
from scripts import mlf_evaluate as ml
from scripts.mlf_external import ROOT, chunk, decode, SIZE
from scripts.mlf_prepare import secondary, leads
from scripts.mlf_freeze import events
from scripts.frec_metrics import update
from scripts.s_data import references
from scripts.verify_assets import digest
from src import pipeline, frec_policy as fp, vfs_policy
from src.research import REPORT, RUN, save
from src.multilead import inputs

CACHE = ROOT / "diverse"


def encode(w, x):
    # Downsample each 96-point waveform and median residual separately.
    shapes = w.reshape(len(x), 2, 8, 2, 4, 3).mean(-1)
    return np.column_stack([x, shapes.transpose(0, 1, 3, 2, 4).reshape(len(x), 128)]).astype(np.float32)


def write(folder, key, patient, arm, block, prior, y, missed, fs, bundle):
    before = events(y, prior, missed)
    low = np.zeros(len(y), np.float32)
    ready = np.zeros(len(y), bool)
    features = np.zeros((len(y), 278), np.float32)
    if block is not None and block[1] is not None:
        b, other, q = block
        masks, low, _ = ml.infer(b, other, q, prior, fs, bundle)
        prior = fp.revise(prior, masks["fusion"])
        features = encode(*inputs(b, other, q))
        ready = ml.reliable(b, other)
    after = events(y, prior, missed)
    dest = folder / (key + ".npz")
    np.savez(dest, x=features, y=y, prior=prior, valid=ready, low=low, cm=after)
    return dict(file=dest.name, patient=patient, arm=arm, sha256=sha(dest)), before, after


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public(db, folder, parents, bundle):
    config = Path(f"configs/mlf-{db}.json")
    if digest(config) != bundle[0]["manifests"][db]:
        raise ValueError("Source changed")
    records = json.loads(config.read_text())
    more = json.loads(Path(f"configs/mlf-more-{db}.json").read_text())
    arms = {}
    for prefix in ("mlf", "mlf-more"):
        arms.update(json.loads((REPORT / f"{prefix}-{db}.json").read_text())["arms"])
    for key, row in records.items():
        path = str(ROOT / db / key)
        for file, value in row["files"].items():
            if sha(ROOT / db / file) != value:
                raise ValueError("Source metadata changed")
        h = wfdb.rdheader(path)
        a = wfdb.rdann(path, "atr")
        blocks = [(k, v["start"], v["sha256"]) for k, v in row["blocks"].items()]
        blocks.extend(("remaining", int(s), v) for s, v in more.get(key, {}).items())
        for arm, start, value in blocks:
            s = decode(chunk(db, key, start, h, value), h)[:, :2]
            centers, prior, block = ml.aligned(s, h.fs, parents)
            ix = np.flatnonzero((a.sample >= start) & (a.sample < start + SIZE))
            ids = [i for i in ix if a.symbol[i] in pipeline.AAMI_MAP]
            if not ids:
                continue
            labels = np.array(["NSVFQ".index(pipeline.AAMI_MAP[a.symbol[i]]) for i in ids])
            y, missed = references(
                centers, np.rint((a.sample[ids] - start) * 360.0 / h.fs).astype(int), labels
            )
            yield (
                write(
                    folder, f"{key}-{start}", row["patient"], arm, block, prior, y, missed, h.fs, bundle
                ),
                arms[arm],
            )


def archived(db, folder, parents, bundle):
    _, _, ssl, rec = parents
    index = json.loads((RUN / f"vft-{db}-index.json").read_text())
    archive = json.loads((REPORT / f"frec-combo-{db}.json").read_text())
    directory = RUN / "vfa-cache" / db
    old = json.loads((directory / "index.json").read_text())["blocks"]
    for row, prev in zip(index["blocks"], old, strict=True):
        name = row["file"]
        file = Path(index["root"]) / name
        if (
            prev["file"] != name
            or sha(file) != row["sha256"]
            or sha(directory / name) != prev["decisions"]
        ):
            raise ValueError("Changed cached inputs")
        key = Path(name).stem.split("-")[1]
        signal, fs = leads(db, key)
        with np.load(Path((RUN / "r-replay.txt").read_text()) / name) as r:
            centers = r["peaks"][r["index"]]
        other = secondary(signal[:, 1], fs, centers)
        with np.load(file) as data, np.load(directory / name) as p:
            b, q, y, missed = [data[k] for k in ("beats", "features", "y", "missed")]
            base = vfs_policy.route(p["previous"], p["hybrid"], fs)
            _, flags, _ = ml.vfs_evaluate.infer(b, q, base, fs, ssl)
            old_labels = vfs_policy.revise(base, flags["review"])
            masks, _ = ml.frec_evaluate.infer(b, q, old_labels, fs, rec)
            prior = fp.revise(old_labels, fp.combine(old_labels, masks)["combined"])
        yield (
            write(folder, key, row["group"], "full", (b, other, q), prior, y, missed, fs, bundle),
            archive,
        )


def prepare(db):
    folder = CACHE / db
    folder.mkdir(exist_ok=True, parents=True)
    bundle = ml.load()
    parents = (
        ml.vft_evaluate.load(),
        ml.vf_policy.load()[1],
        ml.vfs_evaluate.load(),
        ml.frec_evaluate.load(),
    )
    source = public if db in ml.SOURCES else archived
    matrices = {}
    rows = []
    for (row, before, after), archive in source(db, folder, parents, bundle):
        arm = row["arm"]
        if arm not in matrices:
            key = "fusion" if db in ml.SOURCES else "combined"
            expected = update(
                np.array(archive["reference_cm"]), np.array(archive["models"][key]["by_unit"])
            )
            matrices[arm] = (archive["keys"], expected, np.zeros_like(expected))
        units, _, cm = matrices[arm]
        cm[units.index(row["patient"])] += after if db in ml.SOURCES else before
        rows.append(row)
        if len(rows) % 10 == 0:
            print(db, len(rows), flush=True)
    for _, expected, cm in matrices.values():
        np.testing.assert_array_equal(expected, cm)
    save(folder / "index.json", rows)
    print("verified", db, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", choices=["mitdb", "edb", "ltstdb", "sddb"])
    torch.set_num_threads(1)
    with threadpool_limits(1):
        prepare(parser.parse_args().db)
