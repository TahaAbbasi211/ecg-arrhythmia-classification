"""Refit the S model, review cutoff and context rule on rotating patient groups."""

from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from scripts.s_context_calibrate import FROZEN, GRID, select
from scripts.s_context_report import config, prior_by_score
from scripts.s_review_report import queue_limit, summarize
from scripts.s_review_train import cohort, dataset
from scripts.verify_assets import digest
from src.research import REPORT, save
from src.s_review_context import defer

OUTPUT = REPORT / "s-context-crossfit.json"
SEED = 42


def folds(keys):
    if len(set(keys)) != len(keys) or len(keys) % 5 or not keys:
        raise ValueError("Expected five equal groups of unique patients")
    ids = np.random.default_rng(SEED).permutation(sorted(keys))
    return [sorted(block.tolist()) for block in np.split(ids, 5)]


def fit(x, refs, owners):
    # Reproduce the archived S review estimator on the current training partition.
    use = (x[:, 0] > 0) & (refs[:, 0] == refs[:, 1]) & (refs[:, 0] != "Q")
    y = refs[use, 0] == "S"
    _, indices, sizes = np.unique(
        np.char.add(owners[use], y.astype(str)), return_inverse=True, return_counts=True
    )
    estimator = HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.07,
        max_leaf_nodes=10,
        min_samples_leaf=24,
        l2_regularization=3,
        early_stopping=False,
        random_state=SEED,
    )
    return estimator.fit(x[use], y, sample_weight=1 / np.sqrt(sizes[indices]))


def predict(estimator, calibration, test_x):
    x, refs, owner = calibration
    scores = estimator.decision_function(x)
    limit = queue_limit(x, refs, scores)
    eligible = (x[:, 0] > 0) & (scores <= limit)
    masks = np.stack([defer(x, eligible, rule) for rule in GRID])
    # Include the unchanged queue as fallback when no rule meets both floors.
    candidates = np.vstack([masks, np.zeros(len(x), bool)])
    choice = select(candidates, refs, owner, eligible)
    scores = estimator.decision_function(test_x)
    queue = (test_x[:, 0] > 0) & (scores <= limit)
    rule = GRID[choice] if choice < len(GRID) else None
    later = defer(test_x, queue, rule) if rule else np.zeros_like(queue)
    first = queue & ~later
    by_score = prior_by_score(scores, queue, int(first.sum()))
    return dict(original=queue, first=first, score_only=by_score), rule, limit


def metrics(keys, counts, refs, owners, masks):
    result = {}
    for j, ms in enumerate(("100", "150")):
        support = sum(counts[k, ms][0] for k in keys)
        result[ms] = {name: summarize(refs[:, j], owners, mask, support) for name, mask in masks.items()}
    return result


def concentration(owner, refs, masks):
    """Count first-tier false alarms lost by patient, at each matching tolerance."""
    moved = masks["original"] & ~masks["first"]
    out = {}
    for j, ms in enumerate(("100", "150")):
        wrong = ~np.isin(refs[:, j], ["S", "Q"])
        lost = Counter(owner[wrong & moved])
        out[ms] = dict(patients=len(lost), total=sum(lost.values()), top=dict(lost.most_common(5)))
    return out


def run():
    config()
    keys, counts, rows = cohort("development")
    blocks = folds(keys)
    x, refs, owner, _ = dataset(keys, rows)
    pooled = {name: np.zeros(len(x), bool) for name in ("original", "first", "score_only")}
    covered = np.zeros(len(x), int)
    results = []
    for i, held in enumerate(blocks):
        cal = np.isin(owner, blocks[(i + 1) % 5])
        test = np.isin(owner, held)
        train = ~(cal | test)
        clf = fit(x[train], refs[train], owner[train])
        masks, rule, limit = predict(clf, (x[cal], refs[cal], owner[cal]), x[test])
        for name, mask in masks.items():
            pooled[name][test] = mask
        covered[test] += 1
        measures = metrics(held, counts, refs[test], owner[test], masks)
        results.append(
            dict(fold=i, calibration_fold=(i + 1) % 5, rule=rule, limit=float(limit), metrics=measures)
        )
    np.testing.assert_array_equal(covered, 1)
    summary = metrics(keys, counts, refs, owner, pooled)
    files = [
        FROZEN,
        Path("scripts/s_context_crossfit.py"),
        Path("scripts/s_context_report.py"),
        Path("scripts/s_review_train.py"),
    ]
    save(
        OUTPUT,
        dict(
            sources={p.as_posix(): digest(p) for p in files},
            seed=SEED,
            patients=len(keys),
            calls=len(x),
            folds=results,
            pooled=summary,
            deferred_false=concentration(owner, refs, pooled),
        ),
    )
    print(summary["100"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
