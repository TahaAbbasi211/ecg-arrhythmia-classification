"""Patient-grouped RR and QRS ablations on retained NCV S calls, for offline review."""

import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from scripts.s_context_crossfit import folds, SEED
from scripts.s_context_report import prior_by_score
from scripts.s_review_report import summarize
from scripts.verify_assets import digest
from src.research import REPORT, save

OUTPUT = REPORT / "s-rr-qrs.json"
LEDGER = REPORT / "s-rr-qrs-patients.csv"
RR = ("early", "following", "phase", "rr_scale")
QRS = ("query",)
FIELDS = RR + QRS + ("context_match", "v_match")
ARMS = dict(rr=RR, qrs=QRS, combined=RR + QRS, with_peers=FIELDS)
TOLERANCES = ("100", "150")


def load():
    for name in ("ncv-results", "ncv-frozen"):
        sources = json.loads((REPORT / f"{name}.json").read_text())["sources"]
        if any(digest(Path(path)) != sha for path, sha in sources.items()):
            raise ValueError(f"Stale {name} inputs")
    groups = {"development": set(), "held": set()}
    counts = {}
    with (REPORT / "ncv-patients.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["class"] != "S":
                continue
            k, ms = r["patient"], r["tolerance_ms"]
            if (k, ms) in counts:
                raise ValueError("Duplicate patient counts")
            groups[r["sample"]].add(k)
            counts[k, ms] = tuple(int(r[c]) for c in ("references", "adaptive_tp", "adaptive_fp"))
    dev, held = sorted(groups["development"]), sorted(groups["held"])
    if len(dev) != 650 or len(held) != 41 or set(dev).intersection(held):
        raise ValueError("Wrong patient split")
    with (REPORT / "ncv-events.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["changed"] == "0"]
    if any(r["patient"] not in groups[r["sample"]] for r in rows) or len(
        {(r["patient"], r["peak_360hz"]) for r in rows}
    ) != len(rows):
        raise ValueError("Invalid patient or duplicate peak")
    owner = np.array([r["patient"] for r in rows])
    refs = np.array([[r["ref" + ms] for ms in TOLERANCES] for r in rows])
    x = np.array([[float(r[key]) for key in FIELDS] for r in rows])
    if not np.isfinite(x).all() or not np.isin(refs, list("NSVFQU")).all():
        raise ValueError("Invalid evidence or reference")
    for k in dev + held:
        for ms, labels in zip(TOLERANCES, refs[owner == k].T, strict=True):
            tp = (labels == "S").sum()
            fp = len(labels) - tp - (labels == "Q").sum()
            if counts[k, ms][1:] != (tp, fp):
                raise ValueError("Counts disagree with retained S calls")
    return dev, held, counts, owner, refs, x


def partitions(dev, held):
    if set(dev).intersection(held) or len(held) != len(set(held)):
        raise ValueError("Overlapping historical patients")
    blocks = folds(dev)
    for i, test in enumerate(blocks):
        calibration = blocks[(i + 1) % len(blocks)]
        yield sorted(set(dev) - set(test) - set(calibration)), calibration, test


def fit(x, refs, owner):
    # Only consistent, scored calls contribute labels. Downweight long patient-class runs.
    use = (refs[:, 0] == refs[:, 1]) & (refs[:, 0] != "Q")
    y = refs[use, 0] == "S"
    if np.unique(y).size != 2:
        raise ValueError("Both classes required")
    _, index, size = np.unique(
        np.char.add(owner[use], y.astype(str)), return_inverse=True, return_counts=True
    )
    model = HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.07,
        max_leaf_nodes=10,
        min_samples_leaf=24,
        l2_regularization=3,
        early_stopping=False,
        random_state=SEED,
    )
    return model.fit(x[use], y, sample_weight=1 / np.sqrt(size[index]))


def cutoff(scores, refs):
    """Strictly below this logit flags at most 1% of valid calibration S at each tolerance."""
    if scores.ndim != 1 or refs.shape != (len(scores), 2) or not np.isfinite(scores).all():
        raise ValueError("Invalid calibration scores")
    limits = []
    for labels in refs.T:
        positive = np.sort(scores[labels == "S"])
        if not len(positive):
            raise ValueError("Missing calibration S")
        limits.append(positive[len(positive) // 100])
    return float(min(limits))


def equal_workload(margins, valid, fold):
    """Match the combined model's count independently within every test group."""
    matched = {name: np.zeros(len(valid), bool) for name in margins}
    for group in np.unique(fold):
        eligible = valid & (fold == group)
        budget = int((eligible & (margins["combined"] < 0)).sum())
        for name, scores in margins.items():
            matched[name] |= prior_by_score(scores, eligible, budget)
    return matched


def evaluate(dev, held, owner, refs, x):
    valid = x[:, 0] > 0
    historical = valid & np.isin(owner, held)
    margins = {name: np.full(len(x), np.nan) for name in ARMS}
    external = {name: [] for name in ARMS}
    fold = np.full(len(x), -1)
    results = []
    for i, (train, cal, test) in enumerate(partitions(dev, held)):
        train_mask = valid & np.isin(owner, train)
        calibration = valid & np.isin(owner, cal)
        test_mask = np.isin(owner, test)
        fold[test_mask] = i
        test_valid = test_mask & valid
        result = {}
        for name, fields in ARMS.items():
            z = x[:, [FIELDS.index(field) for field in fields]]
            model = fit(z[train_mask], refs[train_mask], owner[train_mask])
            scores = model.decision_function(z[calibration])
            limit = cutoff(scores, refs[calibration])
            margins[name][test_valid] = model.decision_function(z[test_valid]) - limit
            external[name].append(model.decision_function(z[historical]) - limit)
            result[name] = dict(
                limit=round(limit, 8),
                calibration_s=[
                    [int((labels == "S").sum()), int(((labels == "S") & (scores < limit)).sum())]
                    for labels in refs[calibration].T
                ],
            )
        results.append(result)
    if not np.array_equal(fold < 0, np.isin(owner, held)):
        raise ValueError("Missing fold predictions")
    # A negative median requires at least three of the five models to flag the call.
    for name in ARMS:
        margins[name][historical] = np.median(external[name], axis=0)
        if not np.isfinite(margins[name][valid]).all():
            raise ValueError("Missing or non-finite decision")
    masks = {name: valid & (v < 0) for name, v in margins.items()}
    return masks, equal_workload(margins, valid, fold), results


def paired(keys, owner, labels, masks):
    """Paired bootstrap of the difference in fractions flagged, in percentage points."""
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=5000)
    out = {}
    for kind, keep in (("fp", ~np.isin(labels, ["S", "Q"])), ("tp", labels == "S")):
        total = Counter(owner[keep])
        counts = {name: Counter(owner[keep & mask]) for name, mask in masks.items()}
        support = np.array([total[k] for k in keys])
        denominator = weights @ support
        usable = denominator > 0
        if not usable.any():
            raise ValueError(f"No {kind} support for paired comparison")
        out[kind] = {}
        for name in ("rr", "qrs", "with_peers"):
            delta = np.array([counts["combined"][k] - counts[name][k] for k in keys])
            draws = 100 * (weights[usable] @ delta) / denominator[usable]
            out[kind][name] = dict(
                points=round(100 * float(delta.sum()) / int(support.sum()), 4),
                interval=np.percentile(draws, [2.5, 97.5]).round(4).tolist(),
                usable=int(usable.sum()),
            )
    return out


def report(keys, counts, owner, refs, masks, matched):
    group = np.isin(owner, keys)
    local = {name: mask[group] for name, mask in masks.items()}
    fixed = {name: mask[group] for name, mask in matched.items()}
    result = {}
    for ms, labels in zip(TOLERANCES, refs[group].T, strict=True):
        support = sum(counts[k, ms][0] for k in keys)
        metrics = {name: summarize(labels, owner[group], mask, support) for name, mask in local.items()}
        for row in metrics.values():
            tp = row["tp"] - row["flagged_tp"]
            fp = row["fp"] - row["flagged_fp"]
            row["simulated_precision"] = round(tp / (tp + fp), 6) if tp + fp else None
            row["simulated_recall"] = round(tp / support, 6) if support else None
            row["within_one_percent"] = 100 * row["flagged_tp"] <= row["tp"]
        equal = {name: summarize(labels, owner[group], mask, support) for name, mask in fixed.items()}
        result[ms] = dict(
            metrics=metrics,
            combined_minus=paired(keys, owner[group], labels, local),
            equal_workload=equal,
            equal_combined_minus=paired(keys, owner[group], labels, fixed),
        )
    return result


def ledger(dev, held, owner, refs, masks):
    with LEDGER.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "patient",
                "fold",
                "ms",
                "tp",
                "fp",
                "unscored",
                *[f"{name}_{kind}" for name in masks for kind in ("tp", "fp", "unscored")],
            ]
        )
        for i, keys in enumerate([*folds(dev), held]):
            for k in keys:
                here = owner == k
                for ms, labels in zip(TOLERANCES, refs[here].T, strict=True):
                    bins = (labels == "S", ~np.isin(labels, ["S", "Q"]), labels == "Q")
                    writer.writerow(
                        [
                            k,
                            i if i < 5 else "held",
                            ms,
                            *(b.sum() for b in bins),
                            *((b & mask[here]).sum() for mask in masks.values() for b in bins),
                        ]
                    )


def run():
    dev, held, counts, owner, refs, x = load()
    masks, matched, calibration = evaluate(dev, held, owner, refs, x)
    ledger(
        dev,
        held,
        owner,
        refs,
        {**masks, **{"equal_" + name: m for name, m in matched.items() if name != "combined"}},
    )
    groups = {}
    for role, keys in (("development", dev), ("held", held)):
        group = np.isin(owner, keys)
        groups[role] = dict(
            patients=len(keys),
            calls=int(group.sum()),
            missing=int((group & (x[:, 0] == 0)).sum()),
            **report(keys, counts, owner, refs, masks, matched),
        )
        print(
            role,
            [
                (name, row["flagged_fp"], row["flagged_tp"], row["unscored"])
                for name, row in groups[role]["100"]["metrics"].items()
            ],
        )
    paths = [
        Path("scripts/s_rr_qrs.py"),
        Path("scripts/s_context_crossfit.py"),
        Path("scripts/s_context_report.py"),
        Path("scripts/s_review_report.py"),
        REPORT / "ncv-results.json",
        REPORT / "ncv-frozen.json",
        LEDGER,
    ]
    save(
        OUTPUT,
        dict(
            sources={p.as_posix(): digest(p) for p in paths},
            seed=SEED,
            fields=ARMS,
            calibration=calibration,
            groups=groups,
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
