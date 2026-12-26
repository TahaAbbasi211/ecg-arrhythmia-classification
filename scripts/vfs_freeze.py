"""Choose a selective F verifier on development data including all misses."""

import hashlib
from itertools import product
import json
import numpy as np
from scripts.verify_assets import digest
from scripts.vfm_train import development_inputs
from scripts.vft_metrics import matrix, summary
from scripts.vfs_metrics import measure
from src.research import REPORT, RUN, save
from src.vfs_policy import MODELS, flag


TOP = (0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75)
FLOOR = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)


def select(scores, y, patients):
    valid = []
    for rule in product(TOP, FLOOR):
        m = flag(scores, 360, rule)["review"]
        if (y[m] == 3).any():
            continue
        keys, counts = np.unique(patients[m & (y != 4)], return_counts=True)
        valid.append(
            (
                len(keys),
                int(counts.sum() - counts.max(initial=0)),
                int(counts.sum()),
                -rule[0],
                rule[1],
                rule,
            )
        )
    if not valid:
        raise ValueError("No operating point")
    return max(valid)[-1], len(valid)


def main():
    d, vf, use, block, _, _ = development_inputs()
    p = vf.argmax(1)
    p[use] = block["hybrid"]
    f = p == 3
    expected = use | np.isin(d["y"], [2, 3])
    scores = {}
    diagnostics = {}
    for name in MODELS:
        log = json.loads((REPORT / f"vfs-{name}.json").read_text())
        for part, row in enumerate(log["folds"][:4]):
            held = set(d["id"][d["fold"] == part])
            if held != set(row["test"]) or held & set(row["train"]):
                raise ValueError("Wrong patient fold")
        with np.load(RUN / f"vfs-{name}.npz") as z:
            np.testing.assert_array_equal(expected, z["use"])
            scores[name] = z["scores"][f[expected]]
        diagnostics[name] = dict(
            AP=log["AP"],
            identity=np.mean([r["probe"]["accuracy"] for r in log["folds"][:4]]),
            transfer={r["fold"]: r["AP"] for r in log["folds"][4:6]},
        )
    y = d["y"][f]
    rule, n = select(scores, y, d["id"][f])
    variants = flag(scores, 360, rule)
    scenarios = {}
    for key, records in dict(
        pooled=np.ones(len(d["subjects"]), bool),
        without_208=d["subjects"] != "mitdb-208",
        mitdb=np.char.startswith(d["subjects"], "mitdb-"),
        incartdb=np.char.startswith(d["subjects"], "incartdb-"),
    ).items():
        m = records[d["rec"]]
        before = matrix(d["y"][m], p[m], d["missed"][records].sum(0))
        result = {}
        for name, change in variants.items():
            counts = np.bincount(y[change & m[f]], minlength=6)
            counts[4] = 0
            result[name] = measure(before, counts)
        scenarios[key] = dict(reference=summary(before), models=result)
        print(key, scenarios[key]["reference"]["F"], result["review"])
    save(REPORT / "vfs-development.json", dict(diagnostics=diagnostics, scenarios=scenarios))
    parent = REPORT / "vfr-frozen.json"
    cfg = dict(
        primary="review",
        rule=rule,
        grid=[TOP, FLOOR],
        eligible=n,
        variants=list(variants),
        parent=digest(parent),
        checkpoints={k: hashlib.sha256((RUN / f"vfs-{k}.pt").read_bytes()).hexdigest() for k in MODELS},
        cohorts={
            db: digest(REPORT / f"vfa-routing-{db}.json")
            for db in json.loads(parent.read_text())["cohorts"]
        },
    )
    print(rule, n)
    save(REPORT / "vfs-frozen.json", cfg)


if __name__ == "__main__":
    main()
