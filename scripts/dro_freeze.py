"""Lock the rule and comparator before scoring held-out cohorts."""

import json
import numpy as np
from scripts.dro_train import CONFIG, core
from scripts.dro_data import CACHE, sha
from scripts.mlf_freeze import events, counts, report
from scripts.frec_metrics import update
from scripts.verify_assets import digest
from src.dro_policy import decisions, NAMES
from src.research import REPORT, RUN, save

RULE = (0.90, 0.95, 0.95, 0.75, 0.07)
EXTERNAL = ("mitdb", "edb", "ltstdb")


def development_scores(d):
    scores = {}
    weights = {}
    for name in CONFIG:
        log = json.loads((REPORT / f"dro-{name}.json").read_text())
        rows = log["folds"]
        keep = d["id"] != "mitdb-208" if name.startswith("exclude") else np.ones(len(d["id"]), bool)
        for part, row in enumerate(rows[:-1]):
            test = set(d["id"][keep & (d["fold"] == part)])
            if test != set(row["test"]) or test & set(row["train"]):
                raise ValueError("Patient leakage")
        weights[name] = sha(RUN / f"dro-{name}.pt")
        if weights[name] != rows[-1]["sha256"]:
            raise ValueError("Checkpoint changed")
        scores[name] = np.load(RUN / f"dro-{name}.npy")
    if set(scores) != set(NAMES):
        raise ValueError("Missing models")
    # For 208 itself, the original held-out fold already excludes this patient.
    j = d["id"] == "mitdb-208"
    for src, dst in zip(
        ("full", "replicate", "unclustered"), ("exclude", "exclude73", "exclude_plain"), strict=True
    ):
        if not np.isnan(scores[dst][j]).all():
            raise ValueError("Invalid exclusion scores")
        scores[dst][j] = scores[src][j]
    return scores, weights


def evaluate(exploratory=False):
    d, x, data = core()
    units = np.unique(d["id"])
    y = d["y"]
    rec = d["rec"]
    scores, weights = development_scores(d)
    prior = data["prior"]
    masks, _ = decisions(prior, data["valid"], data["low"], x[:, 55], scores, RULE, 360, rec)
    if exploratory:
        from src.dro_policy import supported, morphology

        added = {}
        for i in np.unique(rec):
            j = rec == i
            local, score = decisions(
                prior[j],
                data["valid"][j],
                data["low"][j],
                x[j, 55],
                {k: v[j] for k, v in scores.items()},
                RULE,
                360,
            )
            for k, v in local.items():
                np.testing.assert_array_equal(masks[k][j], v)
            variants = supported(prior[j], x[j], score, local)
            variants.update(morphology(prior[j], x[j], data["valid"][j], score, local))
            for k, m in variants.items():
                added.setdefault(k, np.zeros(len(y), bool))[j] = m
        masks = added
    primary = "dual_support" if exploratory else "robust"
    groups = [d["id"] == key for key in units]
    cm = np.stack([events(y[m], prior[m], d["missed"][np.unique(rec[m])].sum(0)) for m in groups])
    prev = json.loads((REPORT / "mlf-development.json").read_text())
    np.testing.assert_array_equal(units, prev["keys"])
    np.testing.assert_array_equal(
        cm, update(np.array(prev["reference_cm"]), np.array(prev["models"]["fusion"]["by_unit"]))
    )
    switches = {k: np.stack([counts(y, m & v) for m in groups]) for k, v in masks.items()}
    result = report(units, cm, switches, primary=primary)
    keep = units != "mitdb-208"
    result["without_208"] = report(
        units[keep], cm[keep], {k: v[keep] for k, v in switches.items()}, primary=primary
    )
    if exploratory:
        save(REPORT / "dro-followup-development.json", result)
        return
    if result["models"]["robust"]["extra_false_F"]:
        raise ValueError("Impure development rule")
    for k, v in switches.items():
        print(k, v.sum(0), result["models"][k]["benefit"])
    save(REPORT / "dro-development.json", result)
    save(
        REPORT / "dro-frozen.json",
        dict(
            rule=RULE,
            primary=primary,
            variants=list(masks),
            weights=weights,
            parent=digest(REPORT / "mlf-frozen.json"),
            cohorts={db: digest(CACHE / db / "index.json") for db in (*EXTERNAL, "sddb")},
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exploratory", action="store_true")
    evaluate(parser.parse_args().exploratory)
