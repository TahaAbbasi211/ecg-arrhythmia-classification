"""Exploratory patient-disjoint native transfer following the locked replication."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from scripts.cpt_cache import load
from scripts.cpt_inputs import inputs
from scripts.cpt_strict import groups
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.cpt_transfer import transfer
from src.research import REPORT, save


def sources():
    files = [Path("scripts/cpt_crossfit.py"), Path("scripts/cpt_inputs.py")]
    files.extend(REPORT / f"cpt-{n}.json" for n in ("frozen", "results", "replication"))
    return {f.as_posix(): digest(f) for f in files}


def folds(keys):
    return dict(zip(sorted(keys), np.random.default_rng(42).permutation(len(keys)) % 5, strict=True))


def design(k):
    d = inputs(load(k))
    return {n: d[n] for n in ("features", "ok", "peaks", "patient", "ref36", "ref54")}


def crossfit(d, assignment, model):
    if set(assignment) & set(model["patients"]):
        raise ValueError("Donor overlap")
    extra = transfer(d["features"], d["ok"], model)
    x = np.column_stack([d["features"], extra["shape_floor"], extra["joint_floor"]])
    y = (d["ref36"] == 2) & (d["ref54"] == 2)
    use = d["ok"]
    people = d["patient"]
    f = np.array([assignment[k] for k in people])
    votes = np.zeros(len(y), int)
    fits = []
    for a, b in combinations(range(5), 2):
        train = use & (f != a) & (f != b)
        target = y[train].astype(int)
        _, g = np.unique(people[train], return_inverse=True)
        pair = g * 2 + target
        w = 1 / np.sqrt(np.bincount(pair)[pair])
        clf = ExtraTreesClassifier(
            n_estimators=192, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=2
        )
        clf.fit(x[train], target, sample_weight=w)
        score = clf.predict_proba(x)[:, 1]
        for test, calibration in ((a, b), (b, a)):
            controls = use & (f == calibration) & ~y
            maximum = float(score[controls].max())
            limit = max(0.5, maximum + 0.01)
            selected = use & (f == test) & (score > limit)
            votes[selected] += 1
            fits.append(
                dict(
                    test=test,
                    calibration=calibration,
                    training_beats=int(train.sum()),
                    controls=int(controls.sum()),
                    maximum=maximum,
                    limit=limit,
                    selected=int(selected.sum()),
                )
            )
    return votes, fits


def run():
    panels = groups()
    keys = [k for group in panels.values() for k in group]
    assignment = folds(keys)
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(design, keys))
    d = {n: np.concatenate([r[n] for r in rows]) for n in rows[0]}
    votes, fits = crossfit(d, assignment, read("cpt-frozen")["model"])
    records = {}
    for k in keys:
        ix = d["patient"] == k
        events = [
            [int(d["peaks"][i]), int(votes[i]), int(d["ref36"][i]), int(d["ref54"][i])]
            for i in np.flatnonzero(ix & (votes > 0))
        ]
        records[k] = dict(fold=int(assignment[k]), candidates=int(ix.sum()), votes=events)
    for group in panels.values():
        for k, r in group.items():
            if records[k]["candidates"] != r["candidates"]:
                raise ValueError("Changed comparator")
    save(
        REPORT / "cpt-crossfit.json",
        dict(sources=sources(), records=records, fits=fits, minimum_votes=4),
    )


if __name__ == "__main__":
    run()
