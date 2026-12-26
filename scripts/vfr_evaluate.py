"""Frozen replay against the archived mixture decisions on unchanged detector blocks."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch

from scripts import vfc_evaluate, vft_evaluate, vfm_evaluate
from scripts.evaluate import protocols
from scripts.verify_assets import digest
from scripts.vft_metrics import comparison, matrix, summary
from scripts.vft_report import audit
from src.datasets import spec
from src.research import REPORT, RUN, save
from src.vf_multirate import predict, recording, restore
from src.vfr_policy import variants


def load():
    cfg = json.loads((REPORT / "vfr-frozen.json").read_text())
    if cfg["parent"] != digest(REPORT / "vfm-frozen.json"):
        raise ValueError("Mixture changed")
    models = {}
    for name, value in cfg["checkpoints"].items():
        file = RUN / f"vfr-{name}.pt"
        if hashlib.sha256(file.read_bytes()).hexdigest() != value:
            raise ValueError("Changed multirate checkpoint")
        state = torch.load(file, map_location="cpu", weights_only=True)
        models[name] = restore(state), state
    return cfg, models


def infer(vf, previous, beats, features, bundle):
    cfg, models = bundle
    if len(beats) != len(vf) or len(features) != len(vf):
        raise ValueError("Misaligned windows")
    ids = np.flatnonzero(np.isin(previous, [2, 3]))
    w, x = recording(beats, features[:, :14], 360)
    scores = {name: predict(model, state, w[ids], x[ids]) for name, (model, state) in models.items()}
    revised = variants(previous[ids], vf[ids], scores, cfg["rule"])
    results = {}
    for name, p in revised.items():
        labels = previous.copy()
        labels[ids] = p
        results[name] = labels
    return results, ids, scores


def evaluate(db, prior, bundle):
    cfg, _ = bundle
    index = json.loads((RUN / f"vft-{db}-index.json").read_text())
    archive = REPORT / f"vfm-{db}.json"
    if index["parent"] != prior[0]["parent"] or digest(archive) != cfg["cohorts"][db]:
        raise ValueError("Cache or comparator mismatch")
    old = json.loads(archive.read_text())
    keys = old["keys"]
    fs = spec(db)["fs"]
    if fs != old["fs"] or (db == "mitdb" and set(keys) != set(protocols())):
        raise ValueError("Invalid cohort")
    cms = {name: np.zeros((len(keys), 6, 6), int) for name in ("moe", *cfg["variants"])}
    changes = {k: np.zeros((2, 6), int) for k in cfg["variants"]}
    collected = []
    for row in index["blocks"]:
        group = keys.index(row["group"])
        file = Path(index["root"]) / row["file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Changed replay block")
        with np.load(file) as b:
            vf, beats, features = b["vf"], b["beats"], b["features"]
            previous, eligible, _ = vfm_evaluate.infer(vf, beats, features, fs, prior)
            base = previous["moe"]
            preds, ids, scores = infer(vf, base, beats, features, bundle)
            np.testing.assert_array_equal(ids, eligible)
            y, missed = b["y"], b["missed"]
        collected.append(dict(y=y[ids], **scores))
        cms["moe"][group] += matrix(y, base, missed)
        for name, p in preds.items():
            cms[name][group] += matrix(y, p, missed)
            for j, label in enumerate((2, 3)):
                changes[name][j] += np.bincount(y[(base == label) & (base != p)], minlength=6)
    before = cms.pop("moe")
    vfm_evaluate.check_expert(before, old, keys, "moe")
    data = {name: np.concatenate([r[name] for r in collected]) for name in collected[0]}
    y = data.pop("y")
    valid = np.isin(y, [2, 3])
    data["multirate"] = (data["full"] + data["replicate"]) * 0.5
    ap = {
        k: average_precision_score(y[valid] == 3, v[valid]) if (y == 3).any() else None
        for k, v in data.items()
    }
    results = dict(
        keys=keys,
        fs=fs,
        primary=cfg["primary"],
        reference=summary(before.sum(0)),
        reference_cm=before,
        pair_AP=ap,
        models={},
    )
    for name, after in cms.items():
        stats = comparison(before.sum(0), after.sum(0))
        stats.update(
            cm=after.sum(0),
            paired=vft_evaluate.paired(before, after, keys),
            switches_by_truth=changes[name],
            delta_V_by_unit=after[:, :, 2] - before[:, :, 2],
        )
        results["models"][name] = stats
        print(
            db,
            name,
            stats["V_to_F"],
            stats["F_to_V"],
            stats["delta"],
            stats["V"]["f1"],
            stats["F"]["f1"],
            flush=True,
        )
    audit(results)
    save(REPORT / f"vfr-{db}.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = load()
        prior = vfm_evaluate.load_gate(), vft_evaluate.load()[1], vfc_evaluate.load()[1]
        for db in parser.parse_args().datasets:
            if db not in bundle[0]["cohorts"]:
                parser.error("Unknown cohort")
            evaluate(db, prior, bundle)
