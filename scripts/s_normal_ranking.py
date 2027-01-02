"""Exploratory equal-workload comparison on archived CLD S calls, without relabeling."""

import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from scripts.s_review_report import RESULT, bundle, flagged, summarize
from scripts.s_review_train import cohort, dataset, split
from scripts.verify_assets import digest
from src.research import REPORT, save

OUTPUT = REPORT / "s-normal-ranking.json"


def fit_ranker(data):
    x, refs, people, _ = data
    # Rank the chance of a confirmed N at both tolerances. An unscored event
    # cannot count as confirmed N. This is a review yield, not a clinical probability.
    valid = x[:, 0] > 0
    y = (refs[valid] == "N").all(axis=1)
    _, inv, size = np.unique(people[valid], return_inverse=True, return_counts=True)
    model = HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.07,
        max_leaf_nodes=10,
        min_samples_leaf=24,
        l2_regularization=3,
        early_stopping=False,
        random_state=42,
    )
    model.fit(x[valid], y, sample_weight=1 / np.sqrt(size[inv]))
    return model


def prioritize(x, scores, budget):
    valid = np.flatnonzero(x[:, 0] > 0)
    if scores.shape != (len(x),) or not np.isfinite(scores).all() or not 0 <= budget <= len(valid):
        raise ValueError("Invalid normal ranking")
    order = valid[np.argsort(-scores[valid], kind="stable")]
    mask = np.zeros(len(x), bool)
    mask[order[:budget]] = True
    return mask


def evaluate(keys, counts, rows, models):
    original, limit, ranker = models
    x, refs, owners, _ = dataset(keys, rows)
    _, _, base = flagged(x, original, limit)
    selected = prioritize(x, ranker.decision_function(x), int(base.sum()))
    outcome = dict(patients=len(keys), reviewed=int(base.sum()), overlap=int((base & selected).sum()))
    for j, ms in enumerate(("100", "150")):
        support = sum(counts[k, ms][0] for k in keys)
        outcome[ms] = {
            name: summarize(refs[:, j], owners, mask, support)
            for name, mask in (("original", base), ("normal", selected))
        }
    return outcome


def run():
    original = bundle()
    reference = json.loads(RESULT.read_text())
    if any(digest(Path(path)) != sha for path, sha in reference["sources"].items()):
        raise ValueError("Stale CLD audit")
    keys, counts, rows = cohort("development")
    train, cal = split(keys)
    if train != original["fit"] or cal != original["calibration"]:
        raise ValueError("Unexpected patient split")
    models = original, reference["queue_limit"], fit_ranker(dataset(train, rows))
    groups = {"calibration": evaluate(cal, counts, rows, models)}
    seen = set(keys)
    for role in ("held", "second"):
        keys, counts, rows = cohort(role)
        if seen.intersection(keys):
            raise ValueError("Overlapping samples")
        seen.update(keys)
        groups[role] = evaluate(keys, counts, rows, models)
    for role, arm in groups.items():
        for ms in ("100", "150"):
            if arm[ms]["original"] != reference["groups"][role][ms]["queue"]:
                raise ValueError("Comparator drift")
    files = [RESULT, Path("scripts/s_normal_ranking.py")]
    save(OUTPUT, dict(sources={p.as_posix(): digest(p) for p in files}, groups=groups))
    for role, arm in groups.items():
        print(role, arm["reviewed"], arm["100"]["normal"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
