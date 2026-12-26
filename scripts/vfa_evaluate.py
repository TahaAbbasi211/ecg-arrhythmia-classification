"""Frozen replay against the archived multi-resolution decisions on unchanged detector blocks."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts import vfr_evaluate, vft_evaluate, vfm_evaluate
from scripts.evaluate import protocols
from scripts.verify_assets import digest
from scripts.vft_metrics import comparison, matrix, summary
from scripts.vft_report import audit
from src.datasets import spec
from src.research import REPORT, RUN, save

from src.vf_adapt import arbitrate, infer
from src.vf_multirate import predict, recording


def load():
    cfg = json.loads((REPORT / "vfa-frozen.json").read_text())
    path = REPORT / "vfa-training.json"
    if digest(path) != cfg["training"] or digest(REPORT / "vfr-frozen.json") != cfg["parent"]:
        raise ValueError("Prototype or parent changed")
    training = json.loads(path.read_text())
    if training["parent"] != cfg["parent"]:
        raise ValueError("Wrong prototype parent")
    return cfg, training["model"]


def evaluate(db, models, bundle, exploratory=False):
    cfg, _ = bundle
    directory = RUN / "vfa-cache" / db
    index = json.loads((directory / "index.json").read_text())
    original = json.loads((RUN / f"vft-{db}-index.json").read_text())
    archive = REPORT / f"vfr-{db}.json"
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
    prefix = "vfa-routing" if exploratory else "vfa"
    names = ["routed", "arbitrated"] if exploratory else cfg["variants"]
    cms = {name: np.zeros((len(keys), 6, 6), int) for name in ("multirate", *names)}
    changes = {k: np.zeros((2, 6), int) for k in names}
    support = []
    for row in index["blocks"]:
        group = keys.index(row["group"])
        file = Path(original["root"]) / row["file"]
        cache = directory / row["file"]
        for path, key in ((file, "sha256"), (cache, "decisions")):
            if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
                raise ValueError("Changed inputs")
        with np.load(file) as b, np.load(cache) as prior:
            vf, beats, features = b["vf"], b["beats"], b["features"]
            base = prior["previous"]
            eligible = np.flatnonzero(np.isin(base, [2, 3]))
            w, x = recording(beats, features[:, :14], 360)
            neural = np.mean(
                [predict(*models[k], w[eligible], x[eligible]) for k in ("full", "replicate")], axis=0
            )
            preds, ids, stats = infer(
                beats, features, vf, base, prior["hybrid"], prior["moe"], neural, fs, bundle
            )
            np.testing.assert_array_equal(ids, eligible)
            support.append(
                dict(
                    group=row["group"], eligible=len(ids), **{k: stats[k] for k in ("nv", "nf", "ready")}
                )
            )
            if exploratory:
                route, adapt = arbitrate(base, prior["hybrid"], ids, stats, fs, cfg["rule"][2])
                preds = dict(routed=route, arbitrated=adapt)
            y, missed = b["y"], b["missed"]
        cms["multirate"][group] += matrix(y, base, missed)
        for name, p in preds.items():
            cms[name][group] += matrix(y, p, missed)
            for j, label in enumerate((2, 3)):
                changes[name][j] += np.bincount(y[(base == label) & (base != p)], minlength=6)
    before = cms.pop("multirate")
    vfm_evaluate.check_expert(before, old, keys, "multirate")
    results = dict(
        keys=keys,
        fs=fs,
        primary="arbitrated" if exploratory else cfg["primary"],
        reference=summary(before.sum(0)),
        reference_cm=before,
        support=support,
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
    if exploratory:
        results["versus_routed"] = vft_evaluate.paired(cms["routed"], cms["arbitrated"], keys)
    audit(results)
    save(REPORT / f"{prefix}-{db}.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--exploratory", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = load()
        models = vfr_evaluate.load()[1]
        for db in args.datasets:
            if db not in bundle[0]["cohorts"]:
                parser.error("Unknown cohort")
            evaluate(db, models, bundle, args.exploratory)
