"""Frozen replay versus the S-only confirmation baseline with paired cluster intervals."""

import hashlib
import json
import numpy as np
from scripts.ns_inference import load, specialize
from scripts.r_report import paired
from scripts.s_select import summary
from src.research import REPORT, RUN, save


def failures(ref, new):
    failed = []
    for mode in ("full", "matched"):
        for label in "NSV":
            for metric in ("precision", "recall", "f1"):
                key = f"{label}_{metric}"
                a, b = ref[mode][key], new[mode][key]
                if a is None or b is None or b < a or (key == "S_precision" and b == a):
                    failed.append(mode + "." + key)
    return failed


def total(cms):
    cm = cms.sum(0)
    return dict(**summary(dict(full=cm, matched=cm[:4, :4])), cm=cm)


def assess(before, after):
    np.testing.assert_array_equal(before.sum(2), after.sum(2))
    np.testing.assert_array_equal(before[:, :, 2:], after[:, :, 2:])
    if (after[:, :, 1] > before[:, :, 1]).any() or (after < 0).any():
        raise ValueError("Invalid S to N updates")
    result = total(after)
    result["failed"] = failures(total(before), result)
    result["paired"] = paired(before, after)
    result["changed_by_truth"] = (before[:, :, 1] - after[:, :, 1]).sum(0)
    result["improved_units"] = int((before[:, 0, 1] > after[:, 0, 1]).sum())
    result["lost_s_units"] = int((before[:, 1, 1] > after[:, 1, 1]).sum())
    return result


def compare(db, freeze, models):
    source = json.loads((REPORT / f"r-{db}.json").read_text())
    parent = source["freeze"]
    if (
        parent["models"]["shape"] != freeze["peak_filter"]
        or parent["baseline"] != freeze["baseline"]
        or parent["rules"]["S"] != freeze["rule"]
    ):
        raise ValueError("Mismatched peak confirmation")
    rows = list(source["by_unit"])
    before = np.array([source["by_unit"][key]["base-S"]["full"] for key in rows])
    path = RUN / f"ns-{db}.npz"
    checks = json.loads((RUN / "ns-replay.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != checks[db]:
        raise ValueError("Replay cache mismatch")
    with np.load(path) as d:
        unit, y, x = d["unit"], d["y"], d["x"]
    if not set(unit) <= set(rows):
        raise ValueError("Unexpected group")
    result = dict(unit=source["unit"], groups=rows, reference=total(before), models={})
    predictions = specialize(x, freeze, models)
    for name, p in predictions.items():
        changes = np.zeros((len(rows), 6), int)
        for i, key in enumerate(rows):
            use = unit == key
            observed = np.bincount(y[use], minlength=6)
            np.testing.assert_array_equal(before[i, :, 1], observed[[0, 1, 2, 3, 5]])
            changes[i] = np.bincount(y[use & (p == 0)], minlength=6)
        delta = changes[:, [0, 1, 2, 3, 5]]
        after = before.copy()
        after[:, :, 1] -= delta
        after[:, :, 0] += delta
        stats = assess(before, after)
        stats["by_unit_nsvfq_extra"] = {k: c for k, c in zip(rows, changes, strict=True) if c.any()}
        result["models"][name] = stats
        print(
            db,
            name,
            stats["changed_by_truth"],
            stats["full"]["S_precision"],
            stats["failed"],
            flush=True,
        )
    return result


if __name__ == "__main__":
    freeze, models = load()
    save(REPORT / "ns-replay.json", {db: compare(db, freeze, models) for db in freeze["retrospective"]})
