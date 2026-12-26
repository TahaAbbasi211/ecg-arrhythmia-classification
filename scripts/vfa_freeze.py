"""Choose recovery thresholds on development folds, including a stress test without 208."""

import json
from itertools import product
import numpy as np
from scripts.ns_train import data
from scripts.verify_assets import digest
from scripts.vft_metrics import comparison, matrix, summary
from src.research import REPORT, RUN, save
from src.vf_adapt import variants

GRID = [[0.05, 0.1, 0.15, 0.2], [0.3, 0.4, 0.5, 0.6, 0.7], [0, 0.1, 0.2, 0.3, 0.4]]


def main():
    d = data()
    with np.load(RUN / "vfa-oof.npz") as f:
        z = dict(f)
    use = z["use"]
    p = np.load(RUN / "vf-oof.npy").argmax(1)
    np.testing.assert_array_equal(use, np.isin(p, [2, 3]))
    p[use] = z["previous"]
    masks = dict(pooled=np.ones(len(d["subjects"]), bool), without_208=d["subjects"] != "mitdb-208")
    before = {
        k: matrix(d["y"][m[d["rec"]]], p[m[d["rec"]]], d["missed"][m].sum(0)) for k, m in masks.items()
    }
    old = json.loads((REPORT / "vfr-development.json").read_text())["scenarios"]["360"]["models"][
        "multirate"
    ]
    if any(old[k] != v for k, v in summary(before["pooled"]).items()):
        raise ValueError("Wrong baseline")

    def calls(rule):
        return variants(z["previous"], z["hybrid"], z["moe"], z["vf"], z["neural"], z, 360, rule)

    def report(labels, key):
        change = (labels != z["previous"]) & masks[key][d["rec"][use]]
        counts = np.bincount(
            d["y"][use][change], weights=np.where(labels[change] == 2, 1, -1), minlength=6
        ).astype(int)
        counts[4] = 0
        new = before[key].copy()
        new[:, 2] += counts
        new[:, 3] -= counts
        return comparison(before[key], new)

    options = []
    for rule in product(*GRID):
        pred = calls(rule)["adapt"]
        rows = {k: report(pred, k) for k in masks}
        if all(
            r["delta"] <= 0 and all(r[c]["f1"] >= summary(before[k])[c]["f1"] for c in "VF")
            for k, r in rows.items()
        ):
            options.append(
                (
                    -rows["without_208"]["delta"],
                    -rows["pooled"]["delta"],
                    -int((pred != z["previous"]).sum()),
                    rule,
                )
            )
    if not options:
        raise ValueError("No development rule met both constraints")
    rule = max(options)[-1]
    result = calls(rule)
    scenarios = {
        key: dict(reference=summary(cm), models={k: report(labels, key) for k, labels in result.items()})
        for key, cm in before.items()
    }
    save(
        REPORT / "vfa-development.json",
        dict(scenarios=scenarios, supported=np.unique(d["records"][d["rec"][use]][z["ready"] > 0])),
    )
    parent = REPORT / "vfr-frozen.json"
    save(
        REPORT / "vfa-frozen.json",
        dict(
            primary="adapt",
            variants=list(result),
            rule=rule,
            k=5,
            grid=GRID,
            eligible=len(options),
            parent=digest(parent),
            training=digest(REPORT / "vfa-training.json"),
            cohorts={
                db: digest(REPORT / f"vfr-{db}.json") for db in json.loads(parent.read_text())["cohorts"]
            },
        ),
    )
    print(max(options))
    for k, row in scenarios.items():
        print(k, row["reference"]["confusions"], {n: s["confusions"] for n, s in row["models"].items()})


if __name__ == "__main__":
    main()
