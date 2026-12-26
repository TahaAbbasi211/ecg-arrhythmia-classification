"""Frozen replay against the archived selective F review on unchanged detector blocks."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts import vfs_evaluate
from scripts.evaluate import protocols
from scripts.verify_assets import digest
from scripts.vft_metrics import matrix, summary
from scripts.vfs_metrics import reviewed
from scripts.frec_metrics import measure, paired
from src.datasets import spec
from src.research import REPORT, RUN, save
from src.f_recall import inputs, predict, restore
from src.vfs_policy import route, revise
from src.frec_policy import NAMES, signals, variants, combine


def load():
    cfg = json.loads((REPORT / "frec-frozen.json").read_text())
    if cfg["parent"] != digest(REPORT / "vfs-frozen.json") or set(cfg["checkpoints"]) != set(NAMES):
        raise ValueError("Invalid parent or weights")
    models = {}
    for name, value in cfg["checkpoints"].items():
        file = RUN / f"frec-{name}.pt"
        if hashlib.sha256(file.read_bytes()).hexdigest() != value:
            raise ValueError("Encoder changed")
        state = torch.load(file, map_location="cpu", weights_only=True)
        models[name] = restore(state), state
    return cfg, models


def infer(beats, features, previous, fs, bundle):
    cfg, models = bundle
    if len(previous) != len(beats):
        raise ValueError("Misaligned windows")
    w, x = inputs(beats, features)
    normal = previous == 0
    predictions = {}
    for name, model in models.items():
        scores = np.zeros((len(w), 2), np.float32)
        scores[normal] = predict(*model, w[normal], x[normal])
        predictions[name] = scores
    data = signals(features, previous, predictions)
    return variants(data, fs, cfg["rule"]), data


def evaluate(db, bundle, prior_ssl, exploratory=False):
    cfg, _ = bundle
    directory = RUN / "vfa-cache" / db
    index = json.loads((directory / "index.json").read_text())
    original = json.loads((RUN / f"vft-{db}-index.json").read_text())
    archive = REPORT / f"vfs-{db}.json"
    blocks = [{k: v for k, v in row.items() if k != "decisions"} for row in index["blocks"]]
    if (
        blocks != original["blocks"]
        or index["parent"] != prior_ssl[0]["parent"]
        or digest(archive) != cfg["cohorts"][db]
    ):
        raise ValueError("Cache or comparator mismatch")
    old = json.loads(archive.read_text())
    keys = old["keys"]
    fs = spec(db)["fs"]
    if fs != index["fs"] or fs != old["fs"] or (db == "mitdb" and set(keys) != set(protocols())):
        raise ValueError("Invalid cohort")
    before = np.zeros((len(keys), 6, 6), int)
    referrals = np.zeros((len(keys), 6), int)
    names = ("combined", "corroborated", "union") if exploratory else cfg["variants"]
    counts = {k: np.zeros((len(keys), 6), int) for k in names}
    for row in index["blocks"]:
        group = keys.index(row["group"])
        file = Path(original["root"]) / row["file"]
        cache = directory / row["file"]
        for path, key in ((file, "sha256"), (cache, "decisions")):
            if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
                raise ValueError("Changed inputs")
        with np.load(file) as b, np.load(cache) as prior:
            base = route(prior["previous"], prior["hybrid"], fs)
            beats, features = b["beats"], b["features"]
            _, flags, _ = vfs_evaluate.infer(beats, features, base, fs, prior_ssl)
            previous = revise(base, flags["review"])
            if exploratory and (fs < 180 or (previous == 3).sum() < 3):
                masks = {k: np.zeros(len(base), bool) for k in names}
            else:
                masks, _ = infer(beats, features, previous, fs, bundle)
                if exploratory:
                    masks = combine(previous, masks)
            y, missed = b["y"], b["missed"]
        before[group] += matrix(y, base, missed)
        referrals[group] += np.bincount(y[previous == 6], minlength=6)
        for k, m in masks.items():
            if (previous[m] != 0).any():
                raise ValueError("Changed protected class")
            counts[k][group] += np.bincount(y[m], minlength=6)
    referrals[:, 4] = 0
    np.testing.assert_array_equal(before, old["reference_cm"])
    np.testing.assert_array_equal(referrals, old["models"]["review"]["by_unit"])
    before = reviewed(before, referrals)
    results = dict(
        keys=keys,
        fs=fs,
        primary="combined" if exploratory else cfg["primary"],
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
        print(db, name, row["by_truth"], row["F"]["recall"], flush=True)
    prefix = "frec-combo" if exploratory else "frec"
    save(REPORT / f"{prefix}-{db}.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--exploratory", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = load()
        prior_ssl = vfs_evaluate.load()
        for db in args.datasets:
            if db not in bundle[0]["cohorts"]:
                parser.error("Unknown cohort")
            evaluate(db, bundle, prior_ssl, args.exploratory)
