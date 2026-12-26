"""Frozen replay against the archived rate routing on unchanged detector blocks."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts import vfm_evaluate
from scripts.evaluate import protocols
from scripts.verify_assets import digest
from scripts.vft_metrics import matrix, summary
from scripts.vfs_metrics import measure, paired
from src.datasets import spec
from src.research import REPORT, RUN, save
from src.vf_ssl import inputs, predict, restore
from src.vfs_policy import MODELS, flag, route


def load():
    cfg = json.loads((REPORT / "vfs-frozen.json").read_text())
    if cfg["parent"] != digest(REPORT / "vfr-frozen.json") or set(cfg["checkpoints"]) != set(MODELS):
        raise ValueError("Invalid parent or weights")
    models = {}
    for name, value in cfg["checkpoints"].items():
        file = RUN / f"vfs-{name}.pt"
        if hashlib.sha256(file.read_bytes()).hexdigest() != value:
            raise ValueError("Encoder changed")
        state = torch.load(file, map_location="cpu", weights_only=True)
        models[name] = restore(state), state
    return cfg, models


def infer(beats, features, base, fs, bundle):
    cfg, models = bundle
    if len(base) != len(beats):
        raise ValueError("Misaligned windows")
    ids = np.flatnonzero(base == 3)
    w, x = inputs(beats, features)
    scores = {name: predict(*model, w[ids], x[ids])[0] for name, model in models.items()}
    return ids, flag(scores, fs, cfg["rule"]), scores


def evaluate(db, bundle):
    cfg, _ = bundle
    directory = RUN / "vfa-cache" / db
    index = json.loads((directory / "index.json").read_text())
    original = json.loads((RUN / f"vft-{db}-index.json").read_text())
    archive = REPORT / f"vfa-routing-{db}.json"
    blocks = [{k: v for k, v in row.items() if k != "decisions"} for row in index["blocks"]]
    if (
        blocks != original["blocks"]
        or index["parent"] != cfg["parent"]
        or digest(archive) != cfg["cohorts"][db]
    ):
        raise ValueError("Cache or comparator mismatch")
    old = json.loads(archive.read_text())
    keys = old["keys"]
    fs = spec(db)["fs"]
    if fs != index["fs"] or fs != old["fs"] or (db == "mitdb" and set(keys) != set(protocols())):
        raise ValueError("Invalid cohort")
    before = np.zeros((len(keys), 6, 6), int)
    counts = {k: np.zeros((len(keys), 6), int) for k in cfg["variants"]}
    for row in index["blocks"]:
        group = keys.index(row["group"])
        file = Path(original["root"]) / row["file"]
        cache = directory / row["file"]
        for path, key in ((file, "sha256"), (cache, "decisions")):
            if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
                raise ValueError("Changed inputs")
        with np.load(file) as b, np.load(cache) as prior:
            base = route(prior["previous"], prior["hybrid"], fs)
            ids, masks, _ = infer(b["beats"], b["features"], base, fs, bundle)
            y, missed = b["y"], b["missed"]
        before[group] += matrix(y, base, missed)
        for k, m in masks.items():
            counts[k][group] += np.bincount(y[ids[m]], minlength=6)
    vfm_evaluate.check_expert(before, old, keys, "routed")
    results = dict(
        keys=keys,
        fs=fs,
        primary=cfg["primary"],
        reference=summary(before.sum(0)),
        reference_cm=before,
        models={},
    )
    for name, refs in counts.items():
        ignored = int(refs[:, 4].sum())
        refs[:, 4] = 0
        row = measure(before.sum(0), refs.sum(0))
        row.update(ignored_Q=ignored, by_unit=refs, paired=paired(before, refs))
        results["models"][name] = row
        print(db, name, row["by_truth"], row["F"]["f1"], flush=True)
    save(REPORT / f"vfs-{db}.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = load()
        for db in parser.parse_args().datasets:
            if db not in bundle[0]["cohorts"]:
                parser.error("Unknown cohort")
            evaluate(db, bundle)
