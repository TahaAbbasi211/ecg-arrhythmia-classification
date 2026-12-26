"""Replay both original V/F experts and their frozen uncertainty-aware gate."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts import vfc_evaluate, vft_evaluate
from scripts.evaluate import protocols
from scripts.verify_assets import digest
from scripts.vft_metrics import comparison, matrix, summary
from scripts.vft_report import audit
from src.datasets import spec
from src.research import REPORT, RUN, save
from src.vf_moe import inputs, route, VARIANTS
from src import vf_sequence as temporal, vf_contrast as contrast


def load_gate():
    gate = json.loads((REPORT / "vfm-frozen.json").read_text())
    for name, file_hash in gate["experts"].items():
        if digest(REPORT / f"{name}-frozen.json") != file_hash:
            raise ValueError("Expert changed")
    if gate["parent"] != digest(REPORT / "vf-frozen.json") or list(VARIANTS) != gate["variants"]:
        raise ValueError("Changed model configuration")
    return gate


def infer(vf, beats, features, fs, bundle):
    gate, tn, cn = bundle
    if len(beats) != len(vf) or len(features) != len(vf):
        raise ValueError("Misaligned input")
    base = vf.argmax(1)
    ids = np.flatnonzero(np.isin(base, [2, 3]))
    w = temporal.waveform(beats)
    x = np.ascontiguousarray(features[:, temporal.COLUMNS])
    rec = np.zeros(len(vf), int)
    t = [temporal.predict(*tn[k], w, x, rec, ids) for k in ("sequence", "replicate")]
    aux = contrast.descriptors(features)[ids]
    c = [contrast.predict(*cn[k], w[ids], aux) for k in ("full", "replicate")]
    block = inputs(vf[ids], *t, *c, gate["rules"])
    results, detail = route(block, fs, gate)
    labels = dict(reference=base)
    for name, p in dict(hybrid=block["hybrid"], agreement=block["c"], **results).items():
        labels[name] = base.copy()
        labels[name][ids] = p
        if not np.isin(p, [2, 3]).all():
            raise ValueError("Changed protected class")
    return labels, ids, detail


def check_expert(cm, prior, keys, name):
    if keys != prior["keys"]:
        raise ValueError("Unit order changed")
    expected = np.asarray(prior["reference_cm"])
    change = np.asarray(prior["models"][name]["delta_V_by_unit"])
    expected[:, :, 2] += change
    expected[:, :, 3] -= change
    np.testing.assert_array_equal(expected, cm)


def evaluate(db, bundle):
    gate = bundle[0]
    fs = spec(db)["fs"]
    index = json.loads((RUN / f"vft-{db}-index.json").read_text())
    if gate["parent"] != index["parent"]:
        raise ValueError("Changed inputs")
    t, c = [json.loads((REPORT / f"{k}-{db}.json").read_text()) for k in ("vft", "vfc")]
    keys = t["keys"]
    if db == "mitdb" and set(keys) != set(protocols()):
        raise ValueError("Incorrect patient split")
    cms = {
        name: np.zeros((len(keys), 6, 6), int)
        for name in ("reference", "hybrid", "agreement", *VARIANTS)
    }
    sources = Counter()
    quality = {k: Counter() for k in ("straddles", "outside")}
    switches = np.zeros((2, 6), int)
    for row in index["blocks"]:
        file = Path(index["root"]) / row["file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Cache digest mismatch")
        with np.load(file) as b:
            preds, ids, detail = infer(b["vf"], b["beats"], b["features"], fs, bundle)
            y, missed = b["y"], b["missed"]
        for name, p in preds.items():
            cms[name][keys.index(row["group"])] += matrix(y, p, missed)
        for j, k in enumerate([2, 3]):
            m = (preds["reference"] == k) & (preds["moe"] != k)
            switches[j] += np.bincount(y[m], minlength=6)
        sources.update(detail["source"].tolist())
        ix = ids[detail["disputed"]]
        ambiguous = (detail["low"] < gate["cut"]) & (detail["high"] >= gate["cut"])
        for name, m in [("straddles", ambiguous), ("outside", ~ambiguous)]:
            use = ix[m & np.isin(y[ix], [2, 3])]
            quality[name].update(
                disputes=int(m.sum()),
                pairs=len(use),
                errors=int((preds["moe"][use] != y[use]).sum()),
                unguarded_errors=int((preds["no_guard"][use] != y[use]).sum()),
            )
    before = cms.pop("reference")
    np.testing.assert_array_equal(before, t["reference_cm"])
    np.testing.assert_array_equal(before, c["reference_cm"])
    check_expert(cms["hybrid"], t, keys, "hybrid")
    check_expert(cms["agreement"], c, keys, "agreement")
    results = dict(
        primary=gate["primary"],
        keys=keys,
        fs=fs,
        reference=summary(before.sum(0)),
        reference_cm=before,
        sources=dict(sources),
        uncertainty=quality,
        switches_by_truth=switches,
        models={},
        paired={},
    )
    for name, after in cms.items():
        stats = comparison(before.sum(0), after.sum(0))
        stats.update(
            cm=after.sum(0),
            paired=vft_evaluate.paired(before, after, keys),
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
    for name in ("hybrid", "agreement", "rate_only"):
        results["paired"][name] = vft_evaluate.paired(cms[name], cms["moe"], keys)
    audit(results)
    save(REPORT / f"vfm-{db}.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = load_gate(), vft_evaluate.load()[1], vfc_evaluate.load()[1]
        for db in parser.parse_args().datasets:
            if db not in bundle[0]["cohorts"]:
                parser.error("Unknown cohort")
            evaluate(db, bundle)
