"""Describe the development folds and freeze operating points before external scoring."""

import json
import numpy as np
from scripts.ns_train import data
from scripts.s_select import counts
from scripts.verify_assets import digest
from scripts.vf_policy import policies
from scripts.vf_score import evaluate, recognition
from src.ns_decision import combine, revise
from src.ns_rhythm import WIDTHS
from src.r_verify import confirm
from src.research import REPORT, RUN, save

# Source of proposed changes, minimum N score, maximum combined V+F+X score.
SETTINGS = {
    "guard": ["consensus", 0.975, 0.005],
    "broad": ["consensus", 0.90, 0.02],
    "cautious": ["consensus", 0.99, 0.001],
    "strict": ["strict", 0.975, 0.005],
    "short": ["short", 0.975, 0.005],
    "standalone": ["all", 0.975, 0.005],
}


def main():
    d = data()
    y = d["y"]
    parent = json.loads((REPORT / "ns-frozen.json").read_text())
    x = np.load(RUN / "ns-x.npy")
    scores = combine({name: np.load(RUN / f"ns-{name}.npy") for name in WIDTHS})
    scores["strict"] = scores["consensus"]
    pred = d["scores"].argmax(1)
    removed = confirm(
        pred,
        np.load(RUN / "r-shape.npy"),
        None,
        np.load(RUN / "r-input.npy"),
        {"S": parent["rule"]},
        "S",
    )
    if np.any(y[removed] != 5):
        raise ValueError("Invalid confirmation")
    s = (pred == 1) & ~removed
    proposals = {
        k: revise(pred, removed, scores[k], x, parent["settings"][k])[s] == 0
        for k in ("short", "consensus", "strict")
    }
    p = np.load(RUN / "vf-oof.npy")
    masks = policies(proposals, p[s], SETTINGS)
    keys = np.unique(d["id"])
    before = []
    for key in keys:
        m = (d["id"] == key) & ~removed
        before.append(counts(y[m], pred[m], d["missed"][d["subjects"] == key].sum(0))["full"])
    before = np.array(before)
    np.testing.assert_array_equal(
        before.sum(0), json.loads((REPORT / "ns-selection.json").read_text())["cm"]["full"]
    )
    report = evaluate(keys, before, d["id"][s], y[s], p[s], masks)
    report["all_detections"] = recognition(y, p)
    report["fold_results"] = []
    nested = json.loads((REPORT / "ns-nested.json").read_text())
    previous = np.zeros(len(y), bool)
    for row in nested["folds"]:
        test = d["fold"] == row["fold"]
        if set(row["subjects"]) != set(d["id"][test]):
            raise ValueError("Changed nested assignment")
        change = np.zeros(len(y), bool)
        if row["rule"]:
            change = revise(pred, removed, scores["consensus"], x, row["rule"]["setting"]) != pred
        mask = test & change
        np.testing.assert_array_equal(np.bincount(y[mask], minlength=6), row["corrected_by_truth"])
        report["fold_results"].append(dict(fold=row["fold"], recognition=recognition(y[test], p[test])))
        previous |= mask
    candidates = {name: row for name, row in SETTINGS.items() if row[0] == "consensus"}
    nested_changes = policies(dict(proposals, consensus=previous[s]), p[s], candidates)
    report["nested_parent"] = evaluate(
        keys, before, d["id"][s], y[s], p[s], {k: nested_changes[k] for k in ("previous", *candidates)}
    )["policies"]
    eligible = [
        name
        for name in candidates
        if all(
            report[mode][name]["passed"] and not any(report[mode][name]["changes_nsvfqx"][1:])
            for mode in ("nested_parent", "policies")
        )
    ]
    if not eligible:
        raise ValueError("No development rule passed")
    primary = max(eligible, key=lambda k: report["nested_parent"][k]["changes"][0])
    print("Selected", primary)
    save(REPORT / "vf-development.json", report)
    model = digest(RUN / "vf-model.json")
    if model != json.loads((REPORT / "vf-training.json").read_text())["sha256"]:
        raise ValueError("Export changed")
    save(
        REPORT / "vf-frozen.json",
        dict(
            model=model,
            parent=digest(REPORT / "ns-frozen.json"),
            primary=primary,
            settings=SETTINGS,
            retrospective=parent["retrospective"],
            external=dict(
                dataset="ltafdb",
                manifest=digest(REPORT.parents[2] / "configs/ltafdb.json"),
                prefixes=digest(REPORT.parents[2] / "configs/ltafdb-6h.json"),
                channel=0,
                hours=6,
                block_seconds=3600,
            ),
            noise_holdout="bw",
        ),
    )


if __name__ == "__main__":
    main()
