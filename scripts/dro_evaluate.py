"""Frozen replay on disjoint records. Only scores, quality and prior calls enter the policy."""

import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from scripts.dro_data import CACHE, sha
from scripts.dro_train import blocks
from scripts.dro_freeze import EXTERNAL
from scripts.mlf_freeze import counts, report
from scripts.verify_assets import digest
from src.dro_policy import decisions, NAMES
from src.group_dro import predict, restore
from src.research import REPORT, RUN, save


def load():
    cfg = json.loads((REPORT / "dro-frozen.json").read_text())
    if set(cfg["weights"]) != set(NAMES) or cfg["parent"] != digest(REPORT / "mlf-frozen.json"):
        raise ValueError("Invalid parent or weights")
    models = {}
    for k, value in cfg["weights"].items():
        file = RUN / f"dro-{k}.pt"
        if sha(file) != value:
            raise ValueError("Checkpoint changed")
        state = torch.load(file, map_location="cpu", weights_only=True)
        models[k] = restore(state), state
    return cfg, models


def infer(x, prior, valid, low, fs, bundle):
    cfg, models = bundle
    if x.shape != (len(prior), 278):
        raise ValueError("Misaligned features")
    use = (prior == 0) & valid & (fs >= 180)
    scores = {}
    for k, model in models.items():
        scores[k] = np.zeros(len(prior), np.float32)
        scores[k][use] = predict(*model, x[use])
    masks, worst = decisions(prior, valid, low, x[:, 55], scores, cfg["rule"], fs)
    if list(masks) != cfg["variants"]:
        raise ValueError("Variants changed")
    return masks, worst, use


def evaluate(db, bundle, exploratory=False, morphology_check=False):
    cfg, _ = bundle
    if db not in EXTERNAL or digest(CACHE / db / "index.json") != cfg["cohorts"][db]:
        raise ValueError("Invalid test cohort")
    fs = 360 if db == "mitdb" else 250
    arms = {}
    for row, data in blocks(db):
        masks, worst, _ = infer(data["x"], data["prior"], data["valid"], data["low"], fs, bundle)
        if morphology_check:
            from src.dro_policy import morphology

            masks = morphology(data["prior"], data["x"], data["valid"], worst, masks)
        elif exploratory:
            from src.dro_policy import supported

            masks = supported(data["prior"], data["x"], worst, masks)
        group = arms.setdefault(row["arm"], {})
        cm, changes, ignored = group.setdefault(
            row["patient"],
            (np.zeros((6, 7), int), {k: np.zeros(6, int) for k in masks}, dict.fromkeys(masks, 0)),
        )
        cm += data["cm"]
        for k, m in masks.items():
            if data["prior"][m].any():
                raise ValueError("Protected decision changed")
            changes[k] += counts(data["y"], m)
            ignored[k] += int((m & (data["y"] == 4)).sum())
    results = {}
    for arm, group in arms.items():
        units = sorted(group)
        before = np.stack([group[u][0] for u in units])
        switch = {k: np.stack([group[u][1][k] for u in units]) for k in group[units[0]][1]}
        primary = "paired_shape" if morphology_check else "confirmed" if exploratory else cfg["primary"]
        result = report(units, before, switch, primary=primary)
        for k, m in result["models"].items():
            m["ignored_Q"] = sum(group[u][2][k] for u in units)
        results[arm] = result
        print(db, arm, result["reference"]["F"], switch[primary].sum(0), flush=True)
    prefix = "dro-shape" if morphology_check else "dro-support" if exploratory else "dro"
    save(REPORT / f"{prefix}-{db}.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=EXTERNAL)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--exploratory", action="store_true")
    mode.add_argument("--morphology", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = load()
        for db in args.sources:
            evaluate(db, bundle, args.exploratory, args.morphology)
