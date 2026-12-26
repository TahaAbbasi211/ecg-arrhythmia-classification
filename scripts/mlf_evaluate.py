"""Frozen block replay. Keep the two annotation sampling schemes separate."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import wfdb
from scripts import frec_evaluate, vfs_evaluate, vft_evaluate, vf_policy
from scripts.evaluate import protocols
from scripts.frec_metrics import update
from scripts.mlf_external import ROOT, SOURCES, chunk, decode
from scripts.mlf_freeze import counts, events, report
from scripts.mlf_prepare import raw, secondary, leads
from scripts.s_data import detector_inputs, references
from scripts.verify_assets import digest
from src import batch, pipeline, portable, frec_policy, vfs_policy
from src.datasets import spec
from src.fusion import qrs_features
from src.mlf_policy import NAMES, CAP, decisions, limit
from src.multilead import inputs, predict, reliable, restore
from src.p_region import recording
from src.r_verify import evidence
from src.research import REPORT, RUN, save
from src.vf_guard import design


def load():
    cfg = json.loads((REPORT / "mlf-frozen.json").read_text())
    if (
        cfg["parent"] != digest(REPORT / "frec-frozen.json")
        or set(cfg["checkpoints"]) != set(NAMES)
        or cfg["cap"] != CAP
    ):
        raise ValueError("Invalid parent, cap or models")
    models = {}
    for k, value in cfg["checkpoints"].items():
        file = RUN / f"mlf-{k}.pt"
        if hashlib.sha256(file.read_bytes()).hexdigest() != value:
            raise ValueError("Checkpoint changed")
        state = torch.load(file, map_location="cpu", weights_only=True)
        models[k] = restore(state), state
    return cfg, models


def infer(beats, second, features, prior, fs, bundle):
    cfg, models = bundle
    if len(beats) != len(prior):
        raise ValueError("Misaligned decisions")
    scores = {k: np.zeros(len(prior), np.float32) for k in NAMES}
    valid = np.zeros(len(prior), bool)
    if second is not None and len(prior) and fs >= 180:
        w, x = inputs(beats, second, features)
        valid = reliable(beats, second) & (prior == 0)
        for k, model in models.items():
            scores[k][valid] = predict(*model, w[valid], x[valid])
    density = np.full(len(prior), np.mean(prior == 2) if len(prior) else 0.0)
    masks, low = decisions(prior, valid, features[:, 55], density, scores, cfg["rule"], fs)
    if list(masks) != cfg["variants"]:
        raise ValueError("Variant drift")
    return masks, low, valid


def aligned(signal, fs, parents):
    hybrid, tree, ssl, rec = parents
    if fs < 180:
        raise ValueError("Replay requires the high-rate parent route")
    try:
        main = raw(signal[:, 0], fs)
    except portable.SignalError:
        return np.empty(0, int), np.empty(0, int), None
    x, centers, b = detector_inputs(main)
    b = b.astype(np.float32)
    x = x.astype(np.float32)
    f, _ = recording(x, b)
    z = evidence(x, b)
    vf = batch.predict(tree, design(f, z))[:, :5]
    features = qrs_features(b, z)
    base = vft_evaluate.infer(vf, b, features, hybrid)[0]["hybrid"]
    _, flags, _ = vfs_evaluate.infer(b, features, base, fs, ssl)
    old = vfs_policy.revise(base, flags["review"])
    masks, _ = frec_evaluate.infer(b, features, old, fs, rec)
    prior = frec_policy.revise(old, frec_policy.combine(old, masks)["combined"])
    try:
        second = secondary(signal[:, 1], fs, centers)
    except portable.SignalError:
        second = None
    return centers, prior, (b, second, features)


def classify(signal, fs, parents, bundle):
    centers, prior, block = aligned(signal, fs, parents)
    if block is None:
        return centers, prior, None, "primary_gap"
    b, second, features = block
    return (
        centers,
        prior,
        infer(b, second, features, prior, fs, bundle),
        "ok" if second is not None else "secondary_gap",
    )


def evaluate(db, parents, bundle, remaining=False):
    cfg = bundle[0]
    if db in SOURCES:
        path = Path(f"configs/mlf-{db}.json")
        if digest(path) != cfg["manifests"][db]:
            raise ValueError("Changed cohort")
        records = json.loads(path.read_text())
        folder = ROOT / db
    else:
        folder = Path(spec(db)["path"])
        records = {k: dict(patient=k, blocks={"full": dict(start=0)}) for k in protocols()}
    if remaining:
        if db not in SOURCES:
            raise ValueError("No supplemental windows")
        more = json.loads(Path(f"configs/mlf-more-{db}.json").read_text())
        records = {
            key: dict(
                records[key],
                blocks={start: dict(start=int(start), sha256=sha) for start, sha in intervals.items()},
            )
            for key, intervals in more.items()
        }
    groups = {}
    audit = []
    for key, row in records.items():
        path = str(folder / key)
        if db in SOURCES:
            for file, value in row["files"].items():
                if hashlib.sha256((folder / file).read_bytes()).hexdigest() != value:
                    raise ValueError("Changed metadata")
        ann = None
        for arm, block in row["blocks"].items():
            if remaining:
                arm = "remaining"
            start = block["start"]
            if db in SOURCES:
                h = wfdb.rdheader(path)
                signal = decode(chunk(db, key, start, h, block["sha256"]), h)[:, :2]
                fs = h.fs
            else:
                signal, fs = leads(db, key)
            centers, prior, res, status = classify(signal, fs, parents, bundle)
            if ann is None:
                ann = wfdb.rdann(path, "atr")
            ix = np.flatnonzero((ann.sample >= start) & (ann.sample < start + len(signal)))
            ids = np.array([i for i in ix if ann.symbol[i] in pipeline.AAMI_MAP], int)
            info = dict(key=key, arm=arm, status=status, detected=len(centers), references=len(ids))
            if remaining:
                info["start"] = start
            audit.append(info)
            if not len(ids):
                info["status"] = "unannotated"
                continue
            a = np.rint((ann.sample[ids] - start) * 360.0 / fs).astype(int)
            labels = np.array(["NSVFQ".index(pipeline.AAMI_MAP[ann.symbol[i]]) for i in ids])
            y, missed = references(centers, a, labels)
            if res is None:
                masks = {k: np.zeros(0, bool) for k in cfg["variants"]}
                valid = np.zeros(0, bool)
                low = np.empty(0)
            else:
                masks, low, valid = res
            info["valid_N"] = int(valid.sum())
            info["ignored_Q"] = int((masks["fusion"] & (y == 4)).sum())
            # Fixed review budget. No such flags change the automatic labels.
            masks["ranking_only"] = limit(valid, low)
            patient = row["patient"]
            cm, switch = groups.setdefault(arm, {}).setdefault(
                patient, (np.zeros((6, 7), int), {k: np.zeros(6, int) for k in masks})
            )
            cm += events(y, prior, missed)
            for k, m in masks.items():
                if (prior[m] != 0).any():
                    raise ValueError("Changed protected class")
                switch[k] += counts(y, m)
            print(db, key, arm, status, len(y), flush=True)
    results = {}
    for arm, data in groups.items():
        units = sorted(data)
        cm = np.stack([data[u][0] for u in units])
        switch = {k: np.stack([data[u][1][k] for u in units]) for k in data[units[0]][1]}
        if db == "mitdb":
            old = json.loads((REPORT / "frec-combo-mitdb.json").read_text())
            assert units == old["keys"]
            np.testing.assert_array_equal(
                cm, update(np.array(old["reference_cm"]), np.array(old["models"]["combined"]["by_unit"]))
            )
        results[arm] = report(units, cm, switch)
        print(arm, results[arm]["reference"]["F"], switch["fusion"].sum(0))
    prefix = "mlf-more" if remaining else "mlf"
    save(REPORT / f"{prefix}-{db}.json", dict(arms=results, audit=audit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=(*SOURCES, "mitdb"))
    parser.add_argument("--remaining", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = load()
        parents = vft_evaluate.load(), vf_policy.load()[1], vfs_evaluate.load(), frec_evaluate.load()
        for db in args.sources:
            evaluate(db, parents, bundle, args.remaining)
