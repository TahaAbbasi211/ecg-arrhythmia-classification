"""Choose thresholds solely from patient-held-out development predictions."""

import hashlib
from itertools import product
import json
import numpy as np
from sklearn.metrics import average_precision_score
from scripts.ns_train import data
from scripts.verify_assets import digest
from scripts.vft_metrics import comparison, matrix, summary
from src.research import REPORT, RUN, save
from src.vft_decision import revise, variants, blend


LOW = (0, 0.0001, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8)
HIGH = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9999, 1)
WEIGHTS = (0, 0.25, 0.5, 1.0)


def select(y, vf, p, groups, missed):
    base = vf.argmax(1)
    ids = np.isin(base, [2, 3])
    old = [matrix(y[m], base[m], miss) for m, miss in zip(groups, missed, strict=True)]
    reference = [summary(a) for a in old]
    # Precompute the row changes for each direction independently.
    options = []
    for alpha in WEIGHTS:
        prob = blend(p[ids], vf[ids], alpha)
        masks = [m[ids] for m in groups]
        yy = y[ids]

        def counts(mask):
            return np.stack([np.bincount(yy[mask & m], minlength=6) for m in masks])

        v_to_f = {h: counts((base[ids] == 2) & (prob >= h)) for h in HIGH}
        f_to_v = {cut: counts((base[ids] == 3) & (prob <= cut)) for cut in LOW}
        for low, high in product(LOW, HIGH):
            if low >= high:
                continue
            delta = v_to_f[high] - f_to_v[low]
            delta[:, 4] = 0
            cms = np.array(old)
            cms[:, :, 2] -= delta
            cms[:, :, 3] += delta
            new = [summary(a) for a in cms]
            if any(
                r[k] > b[k] for r, b in zip(new, reference, strict=True) for k in ("V_to_F", "F_to_V")
            ):
                continue
            if any(
                r[k]["f1"] < b[k]["f1"] for r, b in zip(new, reference, strict=True) for k in ("V", "F")
            ):
                continue
            gains = [1 - r["confusions"] / b["confusions"] for r, b in zip(new, reference, strict=True)]
            options.append((min(gains), sum(gains), new[0]["F"]["f1"], high - low, (low, high, alpha)))
    if not options:
        raise ValueError("Missing unchanged fallback")
    return max(options)[-1], len(options)


def main():
    d = data()
    y = d["y"]
    vf = np.load(RUN / "vf-oof.npy")
    parent = vf.argmax(1)
    names = ("cnn", "sequence", "replicate")
    scores = variants({k: np.load(RUN / f"vft-{k}.npy") for k in names})
    masks = [np.ones(len(y), bool), d["id"] != "mitdb-208"]
    misses = [d["missed"].sum(0), d["missed"][d["subjects"] != "mitdb-208"].sum(0)]
    keys = ["pooled", "excluding_208"]
    reference = [matrix(y[m], parent[m], miss) for m, miss in zip(masks, misses, strict=True)]
    out = dict(reference={k: summary(cm) for k, cm in zip(keys, reference, strict=True)}, models={})
    rules = {}
    for name, p in scores.items():
        rule, n = select(y, vf, p, masks, misses)
        rules[name] = rule
        pred = revise(vf, p, rule)
        report = dict(rule=rule, eligible=n)
        for key, m, miss, cm in zip(keys, masks, misses, reference, strict=True):
            pair = m & np.isin(y, [2, 3]) & np.isin(parent, [2, 3])
            report[key] = dict(
                **comparison(cm, matrix(y[m], pred[m], miss)),
                pair_AP=average_precision_score(y[pair] == 3, p[pair]),
            )
        out["models"][name] = report
        print(
            name, rule, [(report[k]["V_to_F"], report[k]["F_to_V"], report[k]["F"]["f1"]) for k in keys]
        )
    save(REPORT / "vft-development.json", out)
    frozen = dict(
        primary="hybrid",
        parent=digest(REPORT / "vf-frozen.json"),
        rules=rules,
        checkpoints={k: hashlib.sha256((RUN / f"vft-{k}.pt").read_bytes()).hexdigest() for k in names},
        retrospective=json.loads((REPORT / "fusion-frozen.json").read_text())["retrospective"],
    )
    save(REPORT / "vft-frozen.json", frozen)


if __name__ == "__main__":
    main()
