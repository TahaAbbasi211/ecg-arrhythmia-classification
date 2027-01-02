"""Choose a secondary review tier using only the archived S calibration patients."""

from itertools import product
import json
from pathlib import Path
import numpy as np

from scripts.s_review_report import RESULT, bundle, flagged
from scripts.s_review_train import cohort, dataset, split
from scripts.verify_assets import digest
from src.research import REPORT, save
from src.s_review_context import defer

FROZEN = REPORT / "s-context-frozen.json"
GRID = [
    dict(neighbors=n, coupling=c, spread=s, distance=d)
    for n, c, s, d in product((6, 9, 12), (0.7, 0.725, 0.75), (0.05, 0.075, 0.1), (0.5, 0.75, 1.0))
]


def sources():
    files = [Path("src/s_review_context.py"), Path("scripts/s_context_calibrate.py"), RESULT]
    return {p.as_posix(): digest(p) for p in files}


def inputs():
    original = bundle()
    report = json.loads(RESULT.read_text())
    if any(digest(Path(path)) != sha for path, sha in report["sources"].items()):
        raise ValueError("Review audit has changed")
    return original, report["queue_limit"]


def select(masks, refs, owner, queue):
    """Maximize deferred true S while retaining 90% of false calls and patient coverage."""
    eligible = np.ones(len(masks), bool)
    benefits, costs = [], []
    for labels in refs.T:
        true = queue & (labels == "S")
        wrong = queue & ~np.isin(labels, ["S", "Q"])
        cost = masks[:, wrong].sum(1)
        benefits.append(masks[:, true].sum(1))
        costs.append(cost)
        # A patient counts as covered if at least one of their false calls stays in tier one.
        people = np.unique(owner[wrong])
        uncovered = sum(masks[:, wrong & (owner == k)].all(1) for k in people)
        eligible &= (10 * cost <= wrong.sum()) & (10 * uncovered <= len(people))
    indices = np.flatnonzero(eligible)
    if not len(indices):
        raise ValueError("No feasible S context rule")
    benefit = np.minimum(*benefits)
    cost = np.maximum(*costs)
    # Break ties by retaining more false alarms, then by the declared grid order.
    return int(indices[np.lexsort((indices, cost[indices], -benefit[indices]))[0]])


def calibrate():
    model, limit = inputs()
    keys, _, rows = cohort("development")
    train, cal = split(keys)
    if train != model["fit"] or cal != model["calibration"]:
        raise ValueError("Wrong patient split")
    x, refs, owner, _ = dataset(cal, rows)
    _, _, queue = flagged(x, model, limit)
    masks = np.stack([defer(x, queue, rule) for rule in GRID])
    chosen = select(masks, refs, owner, queue)
    # Refit just the context rule without each patient. The upstream queue stays frozen.
    omitted = {}
    cross = np.zeros(len(x), bool)
    for k in cal:
        keep = owner != k
        i = select(masks[:, keep], refs[keep], owner[keep], queue[keep])
        omitted[k] = i
        cross[~keep] = masks[i, ~keep]
    config = dict(
        sources=sources(),
        grid=GRID,
        chosen=chosen,
        omitted=omitted,
        changed=sum(i != chosen for i in omitted.values()),
        deferred=int(masks[chosen].sum()),
        leave_one_out_deferred=int(cross.sum()),
    )
    save(FROZEN, config)
    print(GRID[chosen], config["changed"], config["deferred"], config["leave_one_out_deferred"])


if __name__ == "__main__":
    calibrate()
