"""Fit a two-way gate on prior held-out predictions of development patients."""

import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from scripts.ns_train import data
from scripts.verify_assets import digest
from scripts.vft_metrics import comparison, matrix, summary
from src.research import CFG, REPORT, RUN, save
from src.vf_moe import inputs, route, VARIANTS


def fit(x, y, patient, draws=256):
    groups, ix, n = np.unique(patient, return_inverse=True, return_counts=True)
    if len(groups) < 2 or len(np.unique(y)) != 2:
        raise ValueError("Need more patients or both expert targets")
    rng = np.random.default_rng(CFG["seed"])
    weights = []
    # Bayesian bootstrap. All beats of a patient share one random multiplier.
    for _ in range(draws):
        sample = rng.exponential(size=len(groups))[ix] / np.sqrt(n[ix])
        sample /= sample.mean()
        model = LogisticRegression(tol=1e-8, max_iter=500)
        model.fit(x, y, sample_weight=sample)
        weights.append(np.r_[model.intercept_, model.coef_[0]])
    return np.array(weights)


def development_inputs():
    d = data()
    vf = np.load(RUN / "vf-oof.npy")
    use = np.isin(vf.argmax(1), [2, 3])
    files = ["vft-sequence", "vft-replicate", "vfc-full", "vfc-replicate"]
    scores = [np.load(RUN / f"{k}.npy")[use] for k in files]
    t, c = [json.loads((REPORT / f"{k}-frozen.json").read_text()) for k in ("vft", "vfc")]
    if c["parent"] != t["parent"] or c["parent"] != digest(REPORT / "vf-frozen.json"):
        raise ValueError("Mismatched parent")
    for k in files:
        rows = json.loads((REPORT / f"{k}.json").read_text())["folds"]
        for i, row in enumerate(rows[:-1]):
            expected = set(d["id"][d["fold"] == i])
            if expected != set(row["test"]) or expected.intersection(row["train"]):
                raise ValueError("Different patient folds")
    rules = [t["rules"]["hybrid"], c["rule"]]
    block = inputs(vf[use], *scores, rules)
    return d, vf, use, block, rules, c


def run():
    d, vf, use, block, rules, c = development_inputs()
    y = d["y"][use]
    selected = (block["t"] != block["c"]) & np.isin(y, [2, 3])
    patients = d["id"][use][selected]
    target = (block["t"] == y)[selected]
    features = block["features"][selected]
    weights = fit(features, target, patients)
    cfg = dict(
        primary="moe",
        rules=rules,
        variants=VARIANTS,
        target_hz=CFG["fs"],
        quantiles=[0.25, 0.5, 0.75],
        cut=0.45,
        floor=0.1,
        weights=weights,
        experts={k: digest(REPORT / f"{k}-frozen.json") for k in ("vft", "vfc")},
        cohorts=list(c["cohorts"]),
        parent=c["parent"],
    )
    results, detail = route(block, CFG["fs"], cfg)
    out = {}
    for key in ["pooled", "excluding_208"]:
        mask = d["id"] != "mitdb-208" if key == "excluding_208" else np.ones(len(use), bool)
        miss = (
            d["missed"][d["subjects"] != "mitdb-208"].sum(0)
            if key == "excluding_208"
            else d["missed"].sum(0)
        )
        base = vf.argmax(1)
        old = matrix(d["y"][mask], base[mask], miss)
        rows = {}
        for name, value in dict(hybrid=block["hybrid"], agreement=block["c"], **results).items():
            pred = base.copy()
            pred[use] = value
            stats = comparison(old, matrix(d["y"][mask], pred[mask], miss))
            rows[name] = stats
            print(key, name, stats["V_to_F"], stats["F_to_V"], stats["confusions"], stats["F"]["f1"])
        out[key] = dict(reference=summary(old), models=rows)
    for expert, tag in [("hybrid", "vft"), ("agreement", "vfc")]:
        prior = json.loads((REPORT / f"{tag}-development.json").read_text())
        for part in out:
            row = prior["models"][expert][part] if tag == "vft" else prior[part]["models"][expert]
            if any(row[k] != v for k, v in out[part]["models"][expert].items()):
                raise ValueError("Out-of-fold comparator changed")
    out.update(
        disagreements=len(detail["disputed"]),
        training_pairs=len(target),
        by_patient={
            k: dict(pairs=int(sum(patients == k)), transformer_correct=int(target[patients == k].sum()))
            for k in np.unique(patients)
        },
    )
    save(REPORT / "vfm-development.json", out)
    save(REPORT / "vfm-frozen.json", cfg)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
