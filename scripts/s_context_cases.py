"""Trace two large N-to-S error clusters in the archived offline review experiment."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts import s_context_crossfit as rotations
from scripts.s_context_calibrate import inputs
from scripts.s_context_report import config, prior_by_score
from scripts.s_review_report import RESULT, flagged, summarize
from scripts.s_review_train import cohort, dataset
from scripts.verify_assets import digest
from src.research import REPORT, save
from src.s_review import FIELDS

OUTPUT = REPORT / "s-context-cases.json"
TARGETS = ("p03288", "p02862")
DENSITY = 24
MEASURES = (
    "nearby",
    "coupling",
    "pause",
    "control_distance",
    "ventricular_distance",
    "median_coupling",
    "pause_mad",
    "median_control",
)


def profile(x, owners, mask):
    """Call-weighted descriptive statistics. Return no estimates for an empty group."""
    return dict(
        calls=int(mask.sum()),
        patients=len(set(owners[mask])),
        medians={field: round(float(np.median(x[mask, FIELDS.index(field)])), 5) for field in MEASURES}
        if mask.any()
        else {},
    )


def trace(x, queued_n, deferred_n, rule):
    """Apply the archived rule one condition at a time to stable N matches."""
    f = dict(zip(FIELDS, x.T, strict=True))
    keep = queued_n.copy()
    counts = dict(queued=int(keep.sum()))
    for name, condition in (
        ("neighbors", f["nearby"] >= rule["neighbors"]),
        ("coupling", (f["median_coupling"] > 0) & (f["median_coupling"] <= rule["coupling"])),
        ("spread", f["pause_mad"] >= rule["spread"]),
        ("distance", f["median_control"] <= rule["distance"]),
    ):
        keep &= condition
        counts[name] = int(keep.sum())
    if not np.array_equal(keep, deferred_n):
        raise ValueError("Rule trace disagrees with deferred N peaks")
    return counts


def density_masks(x, queue, scores):
    """Compare two subsets of the original queue, without labels or patient identifiers."""
    dense = x[:, FIELDS.index("nearby")] >= DENSITY
    selected = queue & dense
    return dict(
        dense_queue=selected,
        score_only=prior_by_score(scores, queue, int(selected.sum())),
        dense_outside=dense & ~queue,
    )


def compare(refs, owners, masks):
    result = {}
    for j, ms in enumerate(("100", "150")):
        result[ms] = {}
        for name, mask in masks.items():
            summary = summarize(refs[:, j], owners, mask, support=0)
            result[ms][name] = {
                k: summary[k]
                for k in (
                    "flagged",
                    "flagged_by_reference",
                    "flagged_fp",
                    "patients_with_flagged_fp",
                    "fp_without_largest",
                )
            }
    return result


def development(archive):
    keys, counts, rows = cohort("development")
    blocks = rotations.folds(keys)
    x, refs, owner, peaks = dataset(keys, rows)
    if (archive["seed"], archive["patients"], archive["calls"]) != (rotations.SEED, len(keys), len(x)):
        raise ValueError("Wrong rotation dataset")
    queue = np.zeros(len(x), bool)
    moved = np.zeros_like(queue)
    outside = ~np.isin(owner, TARGETS)
    comparisons = {}
    cases = {}
    for i, (held, prior) in enumerate(zip(blocks, archive["folds"], strict=True)):
        test = np.isin(owner, held)
        cal = np.isin(owner, blocks[(i + 1) % len(blocks)])
        train = ~(test | cal)
        model = rotations.fit(x[train], refs[train], owner[train])
        masks, rule, limit = rotations.predict(model, (x[cal], refs[cal], owner[cal]), x[test])
        metrics = rotations.metrics(held, counts, refs[test], owner[test], masks)
        if (
            prior["fold"] != i
            or prior["calibration_fold"] != (i + 1) % len(blocks)
            or rule != prior["rule"]
            or not np.isclose(limit, prior["limit"], atol=1e-10, rtol=0)
            or metrics != prior["metrics"]
        ):
            raise ValueError("S review rotation changed")
        queue[test] = masks["original"]
        moved[test] = masks["original"] & ~masks["first"]
        # Remove the two discovery cases before assigning the comparison budget in each fold.
        other = test & outside
        for name, mask in density_masks(
            x[other], queue[other], model.decision_function(x[other])
        ).items():
            comparisons.setdefault(name, np.zeros_like(queue))[other] = mask
        for k in sorted(set(held).intersection(TARGETS)):
            here = owner == k
            stable_n = here & (refs == "N").all(axis=1)
            deferred = stable_n & moved
            if not deferred.any() or rule is None:
                raise ValueError("Missing target errors")
            cases[k] = dict(
                fold=i,
                rule=rule,
                reference_s={ms: counts[k, ms][0] for ms in ("100", "150")},
                calls=compare(
                    refs, owner, dict(retained=here, queued=here & queue, deferred=here & moved)
                ),
                stable_n_trace=trace(x, stable_n & queue, deferred, rule),
                deferred_n=profile(x, owner, deferred),
                first_n=profile(x, owner, stable_n & queue & ~moved),
                first_and_last_peak_360hz=peaks[deferred][[0, -1]].tolist(),
            )
    lost = rotations.concentration(owner, refs, dict(original=queue, first=queue & ~moved))
    if lost != archive["deferred_false"] or set(cases) != set(TARGETS):
        raise ValueError("Deferred error concentration changed")
    for ms in ("100", "150"):
        for k in TARGETS:
            if cases[k]["deferred_n"]["calls"] != lost[ms]["top"][k]:
                raise ValueError("Target errors are not all stable N matches")
    return dict(
        targets=cases,
        other_deferred_n=profile(x, owner, outside & moved & (refs == "N").all(axis=1)),
        other_queued_s=profile(x, owner, outside & queue & (refs == "S").all(axis=1)),
        other_development=compare(refs, owner, dict(queued=outside & queue, **comparisons)),
    )


def historical(model, limit):
    groups = {}
    seen = set(model["fit"] + model["calibration"])
    for role in ("held", "second"):
        keys, _, rows = cohort(role)
        if seen.intersection(keys):
            raise ValueError("Overlapping historical patients")
        seen.update(keys)
        x, refs, owner, _ = dataset(keys, rows)
        scores, _, queue = flagged(x, model, limit)
        groups[role] = compare(refs, owner, dict(queued=queue, **density_masks(x, queue, scores)))
    return groups


def run():
    config()
    model, limit = inputs()
    archive = json.loads(rotations.OUTPUT.read_text())
    if any(digest(Path(p)) != sha for p, sha in archive["sources"].items()):
        raise ValueError("Stale rotation sources")
    files = [rotations.OUTPUT, RESULT, Path("scripts/s_context_cases.py")]
    result = dict(
        sources={p.as_posix(): digest(p) for p in files},
        minimum_neighbors=DENSITY,
        **development(archive),
        historical=historical(model, limit),
    )
    save(OUTPUT, result)
    print({k: case["stable_n_trace"] for k, case in result["targets"].items()})


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
