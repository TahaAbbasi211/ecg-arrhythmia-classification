"""Patient-balanced selection over fixed local and transfer scores."""

from pathlib import Path
import json
import numpy as np
from scripts.lqr_reserve import FILE, held
from scripts.lqr_train import groups, sources, ROOT, REPORT, digest
from sklearn.ensemble import HistGradientBoostingClassifier
from scripts.avd_train import export
from src.lqr_policy import ROUTES, evidence, decide, model_score
from scripts.lqr_cache import development
from threadpoolctl import threadpool_limits
from src.research import save

BANK = REPORT / "lqr-bank.json"
FROZEN = REPORT / "lqr-frozen.json"
FLOORS = (4.5, 5.0, 3.2, 4.0, 4.25, 4.0, 4.0, 4.75, 4.0, 3.8, 4.0)


def inputs():
    files = [
        BANK,
        FILE,
        Path("scripts/lqr_calibrate.py"),
        Path("scripts/lqr_reserve.py"),
        Path("src/lqr_policy.py"),
        Path("scripts/avd_train.py"),
        Path("src/avd.py"),
    ]
    return {f.as_posix(): digest(f) for f in files}


def grid():
    cfg = json.loads(BANK.read_text())
    if cfg["sources"] != sources():
        raise ValueError("Changed bank sources")
    records = groups()
    used = set().union(*records.values())
    if len(used) != 854 or used.intersection(held()) or "p04558" in used:
        raise ValueError("Patient overlap")
    rows = []
    for name, keys in records.items():
        with np.load(ROOT / f"grid-{name}.npz") as file:
            data = dict(file)
        if data["version"].item() != digest(BANK) or not set(data["owner"]) <= set(keys):
            raise ValueError("Wrong development sample")
        rows.append([data[n] for n in ("x", "owner", "a", "b")])
    x, owner, a, b = map(np.concatenate, zip(*rows, strict=True))
    return x, owner, (a == 2) & (b == 2)


def train(x, owner, positive, width):
    _, ids, count = np.unique(owner, return_counts=True, return_inverse=True)
    weights = 1 / np.sqrt(count[ids])
    for label in (True, False):
        mask = positive == label
        weights[mask] *= 0.5 * len(weights) / weights[mask].sum()
    clf = HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=110,
        max_leaf_nodes=10,
        min_samples_leaf=15,
        early_stopping=False,
        l2_regularization=1,
        random_state=62,
    )
    with threadpool_limits(1):
        clf.fit(x[:, :width], positive, sample_weight=weights)
        tree = export(clf)
        np.testing.assert_allclose(model_score(x, tree), clf.decision_function(x[:, :width]), atol=1e-10)
    return tree


def fit(x, owner, positive, weights):
    route, base, cross = evidence(x)
    keep = route >= 0
    x, owner, positive, route, base, cross = [v[keep] for v in (x, owner, positive, route, base, cross)]
    use = np.isin(owner, list(development()))
    tree = train(x[use], owner[use], positive[use], x.shape[1] if max(weights) > 0 else x.shape[1] - 4)
    z = model_score(x, tree)
    boost = []
    limits, chosen, counts = [], [], []
    for i, floor in enumerate(FLOORS):
        m = route == i
        patients, ids = np.unique(owner[m], return_inverse=True)
        good = positive[m]
        support = np.bincount(ids[good], minlength=len(patients))

        def evaluate(params):
            weight, scale = params
            values = (base[m] + scale * z[m]).astype(np.float32) + weight * cross[m].astype(float)
            worst = np.full(len(patients), -np.inf)
            np.maximum.at(worst, ids[~good], values[~good])
            limit = max(floor, np.ceil(100 * worst.max(initial=-np.inf)) / 100 + 0.10)
            selected = values > limit
            recovered = np.bincount(ids[selected], minlength=len(patients))
            # Each eligible patient contributes at most one unit for coverage
            # and one for the proportion of their eligible V recovered.
            utility = (recovered > 0).sum() + (recovered / support.clip(1)).sum()
            return (
                (utility, -scale, -weight),
                limit,
                dict(
                    patients=len(patients),
                    controls=int(np.isfinite(worst).sum()),
                    eligible=int(good.sum()),
                    recovered=int(selected.sum()),
                    helped=int((recovered > 0).sum()),
                ),
            )

        options = ((w, s) for w in weights for s in (0.0, 0.5, 1.0, 2.0, 4.0))
        (_, scale, negative), limit, count = max(map(evaluate, options), key=lambda row: row[0])
        boost.append(-scale)
        limits.append(limit)
        chosen.append(-negative)
        counts.append(count)
    policy = dict(routes=ROUTES, weights=chosen, limits=limits, counts=counts, tree=tree, boost=boost)
    if (decide(x, policy)["active"] & ~positive).any():
        raise ValueError("Calibration violation")
    return policy


if __name__ == "__main__":
    x, owner, positive = grid()
    modes = {}
    for mode, weights in (("local", [0.0]), ("transfer", [0.25, 0.5, 1.0, 1.5, 2.0])):
        modes[mode] = fit(x, owner, positive, weights)
        print(mode, modes[mode]["counts"], flush=True)
    save(FROZEN, dict(sources=inputs(), modes=modes))
