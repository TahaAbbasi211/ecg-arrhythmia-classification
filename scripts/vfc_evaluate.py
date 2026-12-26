"""Frozen replay versus both the five-class reference and the prior CNN/Transformer."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts.evaluate import protocols
from scripts.verify_assets import digest
from scripts.vft_evaluate import paired
from scripts.vft_metrics import comparison, matrix, summary, verify
from scripts.vft_report import audit
from src.research import REPORT, RUN, save
from src.vf_sequence import waveform
from src.vf_contrast import descriptors, predict, restore
from src.vfc_policy import decisions


def load():
    cfg = json.loads((REPORT / "vfc-frozen.json").read_text())
    if cfg["parent"] != digest(REPORT / "vf-frozen.json"):
        raise ValueError("Reference changed")
    models = {}
    for name, checksum in cfg["checkpoints"].items():
        file = RUN / f"vfc-{name}.pt"
        if hashlib.sha256(file.read_bytes()).hexdigest() != checksum:
            raise ValueError("Checkpoint changed")
        state = torch.load(file, map_location="cpu", weights_only=True)
        models[name] = (restore(state), state)
    return cfg, models


def infer(vf, beats, features, bundle):
    cfg, models = bundle
    if len(beats) != len(vf) or len(features) != len(vf):
        raise ValueError("Misaligned inputs")
    base = vf.argmax(1)
    ids = np.flatnonzero(np.isin(base, [2, 3]))
    w = waveform(beats)[ids]
    x = descriptors(features)[ids]
    scores = {name: predict(net, state, w, x) for name, (net, state) in models.items()}
    revised = decisions(vf[ids], scores, cfg["rule"])
    preds = dict(reference=base)
    for name, p in revised.items():
        out = base.copy()
        out[ids] = p
        preds[name] = out
    return preds, ids, scores


def evaluate(db, bundle):
    cfg, _ = bundle
    index = json.loads((RUN / f"vft-{db}-index.json").read_text())
    archive = REPORT / f"vft-{db}.json"
    if index["parent"] != cfg["parent"] or digest(archive) != cfg["cohorts"][db]:
        raise ValueError("Incompatible archive")
    old = json.loads(archive.read_text())
    keys = old["keys"]
    if db == "mitdb" and set(keys) != set(protocols()):
        raise ValueError("Invalid DS2 patient split")
    cms = {name: np.zeros((len(keys), 6, 6), int) for name in ["reference", *cfg["variants"]]}
    changes = {k: np.zeros((2, 6), int) for k in cfg["variants"]}
    for row in index["blocks"]:
        group = keys.index(row["group"])
        file = Path(index["root"]) / row["file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Changed inputs")
        with np.load(file) as b:
            preds, _, _ = infer(b["vf"], b["beats"], b["features"], bundle)
            y, missed = b["y"], b["missed"]
        base = preds["reference"]
        for name, p in preds.items():
            cms[name][group] += matrix(y, p, missed)
            if name != "reference":
                for j, k in enumerate([2, 3]):
                    changes[name][j] += np.bincount(y[(base == k) & (base != p)], minlength=6)
    before = cms.pop("reference")
    np.testing.assert_array_equal(before, old["reference_cm"])
    hybrid = before.copy()
    delta = np.asarray(old["models"]["hybrid"]["delta_V_by_unit"])
    hybrid[:, :, 2] += delta
    hybrid[:, :, 3] -= delta
    verify(before, hybrid)
    np.testing.assert_array_equal(hybrid.sum(0), old["models"]["hybrid"]["cm"])
    primary = cfg["primary"]
    results = dict(
        primary=primary,
        keys=keys,
        reference_cm=before,
        reference=summary(before.sum(0)),
        hybrid=summary(hybrid.sum(0)),
        vs_hybrid=paired(hybrid, cms[primary], keys),
        models={},
    )
    for name, after in cms.items():
        stats = comparison(before.sum(0), after.sum(0))
        stats.update(
            cm=after.sum(0),
            paired=paired(before, after, keys),
            switches_by_truth=changes[name],
            delta_V_by_unit=after[:, :, 2] - before[:, :, 2],
        )
        results["models"][name] = stats
        print(
            db,
            name,
            stats["V_to_F"],
            stats["F_to_V"],
            stats["confusions"],
            stats["V"]["f1"],
            stats["F"]["f1"],
            flush=True,
        )
    audit(results)
    save(REPORT / f"vfc-{db}.json", results)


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
