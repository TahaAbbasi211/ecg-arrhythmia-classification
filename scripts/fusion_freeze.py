"""Use only out-of-fold development scores to select the specialist and review thresholds."""

import json
import numpy as np
from scripts.ns_train import data
from scripts.fusion_score import combine, compare, changes
from scripts.verify_assets import digest
from src.ns_decision import revise
from src.research import REPORT, RUN, save


def select(y, p, dominant, missed, other_missed):
    # Evaluate each distinct threshold exactly, respecting ties.
    valid = np.flatnonzero(y != 4)
    order = valid[np.argsort(-p[valid], kind="stable")]
    ends = np.r_[np.diff(p[order]) != 0, True]

    def f1(keep, m):
        positives = (y[order] == 3) & keep
        tp = positives.cumsum()
        return 2 * tp / (keep.cumsum() + positives.sum() + m)

    full = f1(np.ones(len(order), bool), missed)
    other = f1(~dominant[order], other_missed)
    target = np.minimum(full, other)
    i = np.argmax(np.where(ends, target, -1))
    return float(p[order[i]]), float(target[i])


def main():
    d = data()
    meta = json.loads((REPORT / "fusion-training.json").read_text())
    for name, row in meta["models"].items():
        if digest(RUN / f"fusion-{name}.json") != row["sha256"]:
            raise ValueError("Changed specialist")
    vf = np.load(RUN / "vf-oof.npy")
    scores = combine(vf, {k: np.load(RUN / f"fusion-{k}.npy") for k in meta["models"]})
    y = d["y"]
    ids, n = np.unique(d["id"][y == 3], return_counts=True)
    top = ids[n.argmax()]
    dominant = d["id"] == top
    missed = d["missed"][:, 3].sum()
    other = d["missed"][d["subjects"] != top, 3].sum()
    primary = {}
    thresholds = {}
    for k, p in scores.items():
        cut, target = select(y, p, dominant, missed, other)
        thresholds[k] = cut
        if k != "vf":
            primary[k] = target
    choice = max(primary, key=primary.get)
    report = {}
    for name, mask, m in [
        ("pooled", np.ones(len(y), bool), missed),
        ("excluding_" + top, ~dominant, other),
    ]:
        rows = compare(y[mask], {k: v[mask] for k, v in scores.items()}, vf[mask], thresholds, m)
        report[name] = rows
        for k, r in rows.items():
            print(name, k, r.get("ap"), r["precision"], r["recall"], r["f1"])
    parent = json.loads((REPORT / "ns-frozen.json").read_text())
    pred = d["scores"].argmax(1)
    z = np.load(RUN / "r-input.npy")
    removed = (pred == 1) & (np.load(RUN / "r-shape.npy") >= 0.5) & (z[:, 27] <= 0.2)
    x = np.load(RUN / "ns-x.npy")
    consensus = np.maximum.reduce([np.load(RUN / f"ns-{k}.npy") for k in parent["models"]])
    proposed = pred != revise(pred, removed, consensus, x, parent["settings"]["consensus"])
    limit = min(0.001, thresholds[choice] / 10)
    trial = changes(proposed, vf, scores[choice], limit)
    report["S_changes"] = {k: np.bincount(y[v], minlength=6) for k, v in trial.items()}
    if np.any(y[trial["screened"]] != 0):
        raise ValueError("Invalid development corrections")
    save(REPORT / "fusion-development.json", report)
    save(
        REPORT / "fusion-frozen.json",
        dict(
            models=meta["models"],
            parent=digest(REPORT / "vf-frozen.json"),
            primary=choice,
            thresholds=thresholds,
            limit=limit,
            retrospective=["mitdb", "svdb", "edb", "ltdb", "ltafdb"],
        ),
    )
    print(choice, thresholds, limit, report["S_changes"])


if __name__ == "__main__":
    main()
