"""Select a patient-balanced rule exclusively on development predictions."""

from itertools import product
import json
from pathlib import Path
import hashlib
import numpy as np
from scripts.frec_freeze import baseline
from scripts.frec_metrics import measure, paired
from scripts.vft_metrics import matrix, summary
from scripts.vfs_metrics import reviewed
from scripts.verify_assets import digest
from scripts.mlf_data import ROOT
from scripts.mlf_external import SOURCES
from src.research import REPORT, RUN, save
from src import frec_policy as fp
from src.mlf_policy import NAMES, decisions, CAP, limit
from src.multilead import reliable

GRID = ((0.9, 0.925, 0.95, 0.975, 0.99), (0.5, 0.75, 0.9, 0.95), (0.08, 0.1, 0.15, 0.2), (0, 0.05, 0.1))


def select(prior, quality, residual, density, scores, rec, y, patient):
    low = np.minimum(scores["cross"], scores["replicate"])
    eligible = (prior == 0) & quality
    options = []
    for rule in product(*GRID):
        cut, pool, delta, burden = rule
        mask = (
            eligible
            & (low >= cut)
            & (scores["pooled"] >= pool)
            & (residual >= delta)
            & (density >= burden)
        )
        change = limit(mask, low, rec)
        if not change.any() or (y[change] != 3).any():
            continue
        keys, counts = np.unique(patient[change], return_counts=True)
        options.append((len(keys), int(change.sum() - counts.max()), int(change.sum()), -burden, rule))
    if not options:
        raise ValueError("No pure operating point")
    return max(options)[-1], len(options)


def counts(y, mask):
    return np.bincount(y[mask & (y != 4)], minlength=6)


def events(y, prior, missed):
    return reviewed(matrix(y, np.where(prior == 6, 3, prior), missed), counts(y, prior == 6))


def report(units, cm, switch, primary="fusion"):
    total = cm.sum(0)
    models = {}
    for k, m in switch.items():
        stats = measure(total, m.sum(0))
        gain = m[:, 3]
        models[k] = dict(
            **stats,
            by_unit=m,
            benefit=int((gain > 0).sum()),
            harmed_N=int((m[:, 0] > 0).sum()),
            outside_largest=int(gain.sum() - gain.max()),
        )
    return dict(
        keys=units,
        reference_cm=cm,
        reference=summary(total),
        models=models,
        paired=paired(cm, switch[primary]),
    )


def development():
    d, _, prev = baseline()
    y = d["y"]
    rec = d["rec"]
    x = np.load(RUN / "fusion-x.npy", mmap_mode="r")
    pred = {k: np.load(RUN / f"frec-{k}.npy") for k in fp.NAMES}
    parent = REPORT / "frec-frozen.json"
    old = json.loads(parent.read_text())
    prior = prev.copy()
    quality = np.zeros(len(y), bool)
    density = np.zeros(len(y))
    second = np.load(ROOT / "development.npy", mmap_mode="r")
    with np.load(RUN / "p-development.npz") as f:
        first = f["b"]
    for i in np.unique(rec):
        j = rec == i
        values = fp.signals(x[j], prev[j], {k: v[j] for k, v in pred.items()})
        masks = fp.variants(values, 360, old["rule"])
        prior[j] = fp.revise(prev[j], fp.combine(prev[j], masks)["combined"])
        quality[j] = reliable(first[j], second[j])
        density[j] = (prior[j] == 2).mean()
    scores = {}
    for k in NAMES:
        log = json.loads((REPORT / f"mlf-{k}.json").read_text())
        for part, row in enumerate(log["folds"][:4]):
            held = set(d["id"][d["fold"] == part])
            if held != set(row["test"]) or held & set(row["train"]):
                raise ValueError("Patient leakage")
        scores[k] = np.load(RUN / f"mlf-{k}.npy")
    args = (prior, quality, x[:, 55], density, scores)
    return d, args


def main():
    d, args = development()
    prior = args[0]
    rec, y = d["rec"], d["y"]
    parent = REPORT / "frec-frozen.json"
    rule, n = select(*args, rec, y, d["id"])
    changes, _ = decisions(*args, rule, 360, rec)
    units = np.unique(d["id"])
    groups = [d["id"] == key for key in units]
    cm = np.stack([events(y[m], prior[m], d["missed"][np.unique(rec[m])].sum(0)) for m in groups])
    switch = {k: np.stack([counts(y, m & v) for m in groups]) for k, v in changes.items()}
    result = report(units, cm, switch)
    keep = ~np.isin(units, d["id"][d["subjects"][rec] == "mitdb-208"])
    result["without_208"] = report(units[keep], cm[keep], {k: m[keep] for k, m in switch.items()})
    save(REPORT / "mlf-development.json", result)
    print(rule, n, result["reference"]["F"])
    for k, v in result["models"].items():
        print(k, v["by_truth"], v["benefit"])
    cfg = dict(
        primary="fusion",
        rule=rule,
        cap=CAP,
        grid=GRID,
        eligible=n,
        variants=list(changes),
        parent=digest(parent),
        checkpoints={k: hashlib.sha256((RUN / f"mlf-{k}.pt").read_bytes()).hexdigest() for k in NAMES},
        manifests={db: digest(Path(f"configs/mlf-{db}.json")) for db in SOURCES},
    )
    save(REPORT / "mlf-frozen.json", cfg)


if __name__ == "__main__":
    main()
