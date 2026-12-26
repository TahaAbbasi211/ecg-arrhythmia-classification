"""Select the agreement policy only on development patients. Lock all replay inputs."""

import json
import hashlib
from itertools import product
import numpy as np
from scripts.ns_train import data
from scripts.verify_assets import digest
from scripts.vft_metrics import comparison, matrix, summary
from src.research import REPORT, RUN, save
from src.vfc_policy import decisions
from src.vft_decision import blend

NAMES = ("full", "replicate", "global_only", "random_only", "bce_only")
LOW = (0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1)
HIGH = (0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 1)


def choose(vf, scores, truth, masks, old):
    base = vf.argmax(1)
    bounded = np.where(
        base == 3,
        np.maximum(scores["full"], scores["replicate"]),
        np.minimum(scores["full"], scores["replicate"]),
    )
    prob = blend(bounded, vf, 1)
    refs = [summary(cm) for cm in old]
    options = []
    for low, high in product(LOW, HIGH):
        to_v = (base == 3) & (prob <= low)
        to_f = (base == 2) & (prob >= high)
        gains = []
        for m, cm, ref in zip(masks, old, refs, strict=True):
            diff = np.bincount(truth[m & to_v], minlength=6) - np.bincount(truth[m & to_f], minlength=6)
            diff[4] = 0
            new = cm.copy()
            new[:, 2] += diff
            new[:, 3] -= diff
            stats = comparison(cm, new)
            if any(stats[k] > ref[k] for k in ("V_to_F", "F_to_V")) or any(
                stats[k]["f1"] < ref[k]["f1"] for k in "VF"
            ):
                break
            gains.append(-stats["delta"])
        if len(gains) == len(old):
            options.append((min(gains), sum(gains), high - low, (low, high, 1)))
    if not options:
        raise ValueError("Missing unchanged rule")
    return max(options)[-1], len(options)


def main():
    d = data()
    y = d["y"]
    vf = np.load(RUN / "vf-oof.npy")
    scores = {name: np.load(RUN / f"vfc-{name}.npy") for name in NAMES}
    masks = [np.ones(len(y), bool), d["id"] != "mitdb-208"]
    misses = [d["missed"].sum(0), d["missed"][d["subjects"] != "mitdb-208"].sum(0)]
    base = vf.argmax(1)
    old = [matrix(y[m], base[m], miss) for m, miss in zip(masks, misses, strict=True)]
    rule, n = choose(vf, scores, y, masks, old)
    print("Selected", rule, n, flush=True)
    preds = decisions(vf, scores, rule)
    out = {}
    for key, m, miss, cm in zip(("pooled", "excluding_208"), masks, misses, old, strict=True):
        rows = {name: comparison(cm, matrix(y[m], pred[m], miss)) for name, pred in preds.items()}
        out[key] = dict(reference=summary(cm), models=rows)
        for name, r in rows.items():
            print(key, name, r["V_to_F"], r["F_to_V"], r["confusions"], r["F"]["f1"])
    save(REPORT / "vfc-development.json", out)
    parent = digest(REPORT / "vf-frozen.json")
    previous = json.loads((REPORT / "vft-frozen.json").read_text())
    if previous["parent"] != parent:
        raise ValueError("Incompatible reference")
    save(
        REPORT / "vfc-frozen.json",
        dict(
            primary="agreement",
            rule=rule,
            eligible=n,
            low_grid=LOW,
            high_grid=HIGH,
            variants=list(preds),
            parent=parent,
            checkpoints={
                k: hashlib.sha256((RUN / f"vfc-{k}.pt").read_bytes()).hexdigest() for k in NAMES
            },
            cohorts={db: digest(REPORT / f"vft-{db}.json") for db in previous["retrospective"]},
        ),
    )


if __name__ == "__main__":
    main()
