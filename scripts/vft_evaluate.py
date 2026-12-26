"""Frozen pair-only replay. Validate every patient's original N, S and X calls."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch

from scripts.verify_assets import digest
from scripts.vft_metrics import comparison, matrix, summary, verify
from scripts.r_report import interval
from src.research import CFG, REPORT, RUN, save
from src.vf_sequence import COLUMNS, predict, restore, waveform
from src.vft_decision import revise, variants


def load():
    freeze = json.loads((REPORT / "vft-frozen.json").read_text())
    if freeze["parent"] != digest(REPORT / "vf-frozen.json"):
        raise ValueError("Wrong five-class reference")
    models = {}
    for name, checksum in freeze["checkpoints"].items():
        file = RUN / f"vft-{name}.pt"
        if hashlib.sha256(file.read_bytes()).hexdigest() != checksum:
            raise ValueError("Checkpoint changed")
        state = torch.load(file, map_location="cpu", weights_only=True)
        models[name] = (restore(state), state)
    return freeze, models


def infer(vf, beats, features, bundle):
    cfg, models = bundle
    base = vf.argmax(1)
    ids = np.flatnonzero(np.isin(base, [2, 3]))
    w = waveform(beats)
    aux = np.ascontiguousarray(features[:, COLUMNS])
    rec = np.zeros(len(vf), int)
    scores = variants({k: predict(net, state, w, aux, rec, ids) for k, (net, state) in models.items()})
    result = dict(reference=base)
    for k, rule in {**cfg["rules"], "cnn_same_rule": cfg["rules"]["hybrid"]}.items():
        pred = base.copy()
        p = scores["cnn" if k == "cnn_same_rule" else k]
        pred[ids] = revise(vf[ids], p, rule)
        if not np.array_equal(np.isin(pred, [2, 3]), np.isin(base, [2, 3])) or not np.array_equal(
            pred[~np.isin(base, [2, 3])], base[~np.isin(base, [2, 3])]
        ):
            raise ValueError("Invalid change outside V/F")
        result[k] = pred
    agree = (result["sequence"] == result["replicate"]) & (result["sequence"] == result["cnn"])
    result["unanimous"] = np.where(agree, result["sequence"], base)
    return result, ids, scores


def paired(a, b, keys):
    verify(a, b)
    delta = b[:, 2, 3] + b[:, 3, 2] - a[:, 2, 3] - a[:, 3, 2]
    ids = np.random.default_rng(CFG["seed"]).integers(len(keys), size=(CFG["bootstrap"], len(keys)))
    out = dict(
        improved=[k for k, d in zip(keys, delta, strict=True) if d < 0],
        worse=[k for k, d in zip(keys, delta, strict=True) if d > 0],
        delta=interval(delta[ids].sum(1)),
    )

    def f1(cm, i):
        den = cm[:, i, :].sum(1) + cm[:, :, i].sum(1)
        return np.divide(
            2 * cm[:, i, i], den, out=np.full(len(cm), np.nan), where=cm[:, i, :].sum(1) > 0
        )

    old, new = (arr[ids].sum(1) for arr in (a, b))
    for k, i in (("V", 2), ("F", 3)):
        out[k + "_f1"] = interval(f1(new, i) - f1(old, i))
    return out


def evaluate(db, bundle):
    cfg, _ = bundle
    index = json.loads((RUN / f"vft-{db}-index.json").read_text())
    if index["parent"] != cfg["parent"]:
        raise ValueError("Cache parent changed")
    old = json.loads((REPORT / f"fusion-{db}.json").read_text())["groups"]
    keys = list(old)
    cms = {
        name: np.zeros((len(keys), 6, 6), int)
        for name in ("reference", *cfg["rules"], "cnn_same_rule", "unanimous")
    }
    ap = []
    changes = {k: np.zeros((2, 6), int) for k in cms if k != "reference"}
    for row in index["blocks"]:
        group = keys.index(row["group"])
        file = Path(index["root"]) / row["file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Changed inputs")
        with np.load(file) as block:
            vf, y, missed = block["vf"], block["y"], block["missed"]
            results, ids, scores = infer(vf, block["beats"], block["features"], bundle)
        base = results["reference"]
        for name, p in results.items():
            cms[name][group] += matrix(y, p, missed)
            if name != "reference":
                for j, label in enumerate((2, 3)):
                    changes[name][j] += np.bincount(y[(base == label) & (base != p)], minlength=6)
        pair = vf[ids, 3] / np.maximum(vf[ids, 2:4].sum(1), 1e-12)
        ap.append(dict(y=y[ids], reference=pair, **scores))
    before = cms.pop("reference")
    for key, cm in zip(keys, before, strict=True):
        expected = old[key]["previous"]
        np.testing.assert_array_equal(
            cm[:, 3][[0, 1, 2, 3, 5]], np.array(expected["by_truth"])[[0, 1, 2, 3, 5]]
        )
        if cm[3].sum() != expected["support"]:
            raise ValueError("Changed F support")
    data = {name: np.concatenate([a[name] for a in ap]) for name in ap[0]}
    valid = np.isin(data["y"], [2, 3])
    target = data.pop("y")[valid] == 3
    ranking = {
        k: average_precision_score(target, v[valid]) if target.any() else None for k, v in data.items()
    }
    result = dict(
        primary=cfg["primary"],
        keys=keys,
        pair_AP=ranking,
        reference=summary(before.sum(0)),
        reference_cm=before,
        models={},
    )
    for name, after in cms.items():
        stats = comparison(before.sum(0), after.sum(0))
        stats.update(
            paired=paired(before, after, keys),
            switches_by_truth=changes[name],
            delta_V_by_unit=after[:, :, 2] - before[:, :, 2],
            cm=after.sum(0),
        )
        result["models"][name] = stats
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
    save(REPORT / f"vft-{db}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = load()
        for db in parser.parse_args().datasets:
            if db not in bundle[0]["retrospective"]:
                parser.error("Unknown cohort")
            evaluate(db, bundle)
