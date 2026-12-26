"""Choose thresholds using out-of-fold development predictions only."""

import hashlib
from itertools import product
import json
import numpy as np
from scripts.verify_assets import digest
from scripts.vfm_train import development_inputs
from scripts.vft_metrics import matrix, summary
from scripts.vfs_metrics import reviewed
from scripts.frec_metrics import measure
from src.research import REPORT, RUN, save
from src.vfs_policy import MODELS, flag, revise
from src.frec_policy import NAMES, signals, variants, combine

GRID = (
    (0.1, 0.25, 0.5, 0.75, 0.9),
    (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4),
    (0.0, 0.05, 0.075, 0.08, 0.1, 0.15),
)


def select(data, y, patients):
    options = []
    ids = np.flatnonzero(data["normal"] & (data["consensus"] >= 0.1))
    candidates = {k: v[ids] for k, v in data.items()}
    for rule in product(*GRID):
        m = ids[variants(candidates, 360, rule)["recovery"]]
        if not len(m) or (y[m] != 3).any():
            continue
        keys, counts = np.unique(patients[m], return_counts=True)
        options.append((len(keys), int(len(m) - counts.max()), len(m), rule))
    if not options:
        raise ValueError("No pure recovery operating point in development")
    return max(options)[-1], len(options)


def baseline():
    d, vf, use, block, _, _ = development_inputs()
    p = vf.argmax(1)
    p[use] = block["hybrid"]
    f = p == 3
    expected = use | np.isin(d["y"], [2, 3])
    scores = {}
    for name in MODELS:
        with np.load(RUN / f"vfs-{name}.npz") as z:
            np.testing.assert_array_equal(expected, z["use"])
            scores[name] = z["scores"][f[expected]]
    cfg = json.loads((REPORT / "vfs-frozen.json").read_text())
    previous = revise(p, flag(scores, 360, cfg["rule"])["review"])
    return d, p, previous


def main():
    d, p, previous = baseline()
    y = d["y"]
    features = np.load(RUN / "fusion-x.npy", mmap_mode="r")
    predictions = {}
    for name in NAMES:
        log = json.loads((REPORT / f"frec-{name}.json").read_text())
        for part, row in enumerate(log["folds"][:4]):
            held = set(d["id"][d["fold"] == part])
            if held != set(row["test"]) or held & set(row["train"]):
                raise ValueError("Patient leakage")
        predictions[name] = np.load(RUN / f"frec-{name}.npy")
    data = {}
    for rec in np.unique(d["rec"]):
        j = d["rec"] == rec
        values = signals(features[j], previous[j], {k: v[j] for k, v in predictions.items()})
        for k, v in values.items():
            if k not in data:
                data[k] = np.empty(len(j), dtype=v.dtype)
            data[k][j] = v
    rule, num = select(data, y, d["id"])
    print("Selected", rule, num)
    result = variants(data, 360, rule)
    followup = {}
    for rec in np.unique(d["rec"]):
        j = d["rec"] == rec
        for k, v in combine(previous[j], {k: m[j] for k, m in result.items()}).items():
            if k not in followup:
                followup[k] = np.zeros(len(y), bool)
            followup[k][j] = v
    scenarios = {}
    extra = {}
    for key, records in dict(
        pooled=np.ones(len(d["subjects"]), bool),
        without_208=d["subjects"] != "mitdb-208",
        mitdb=np.char.startswith(d["subjects"], "mitdb-"),
        incartdb=np.char.startswith(d["subjects"], "incartdb-"),
    ).items():
        m = records[d["rec"]]
        base = matrix(y[m], p[m], d["missed"][records].sum(0))
        referrals = np.bincount(y[m & (previous == 6) & (y != 4)], minlength=6)
        before = reviewed(base, referrals)
        stats = {
            k: measure(before, np.bincount(y[m & change & (y != 4)], minlength=6))
            for k, change in result.items()
        }
        scenarios[key] = dict(reference=summary(before), models=stats)
        extra[key] = {
            k: measure(before, np.bincount(y[m & change & (y != 4)], minlength=6))
            for k, change in followup.items()
        }
        print(key, stats["recovery"]["by_truth"], stats["recovery"]["F"])
    save(
        REPORT / "frec-development.json",
        dict(scenarios=scenarios, patients=np.unique(d["id"][result["recovery"]])),
    )
    save(REPORT / "frec-combo-development.json", extra)
    parent = REPORT / "vfs-frozen.json"
    cfg = dict(
        primary="recovery",
        rule=rule,
        grid=GRID,
        eligible=num,
        variants=list(result),
        parent=digest(parent),
        checkpoints={k: hashlib.sha256((RUN / f"frec-{k}.pt").read_bytes()).hexdigest() for k in NAMES},
        cohorts={
            db: digest(REPORT / f"vfs-{db}.json") for db in json.loads(parent.read_text())["cohorts"]
        },
    )
    save(REPORT / "frec-frozen.json", cfg)


if __name__ == "__main__":
    main()
