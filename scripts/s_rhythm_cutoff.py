"""Patient-grouped validation of recording-adaptive thresholds for offline S review."""

import csv
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from scripts import s_rr_qrs as base
from scripts.s_context_report import prior_by_score
from scripts.s_review_report import summarize
from scripts.verify_assets import digest
from src import s_rhythm_cutoff as rhythm
from src.research import REPORT, save

OUTPUT = REPORT / "s-rhythm-cutoff.json"
LEDGER = REPORT / "s-rhythm-cutoff-patients.csv"
MODELS = ("rr", "combined")
POLICIES = ("prior", "conservative", "adaptive")


def thresholds(scores, refs, owner, band):
    prior = base.cutoff(scores, refs)
    fixed = rhythm.conservative_limit(scores, refs)
    limits = rhythm.calibrate(scores, refs, owner, band, prior)
    selected = rhythm.margin(scores, band, limits) < 0
    groups = []
    for i, limit in enumerate(limits):
        here = band == i
        data = {}
        for ms, y in zip(base.TOLERANCES, refs.T, strict=True):
            tp = here & (y == "S")
            hits = int((tp & selected).sum())
            if hits * 200 > tp.sum():
                raise ValueError("Calibration budget exceeded")
            data[ms] = dict(patients=len(set(owner[tp])), tp=int(tp.sum()), flagged_tp=hits)
        groups.append(dict(limit=limit, **data))
    return dict(prior=prior, conservative=fixed, adaptive=limits), groups


def evaluate(model_name, dev, held, owner, refs, x, scale):
    z = x[:, [base.FIELDS.index(name) for name in base.ARMS[model_name]]]
    valid = scale > 0
    historical = valid & np.isin(owner, held)
    fold = np.full(len(x), -1)
    margins = {k: np.full(len(x), np.inf) for k in POLICIES}
    external = {k: [] for k in POLICIES}
    details = []
    for i, (fit, cal, test) in enumerate(base.partitions(dev, held)):
        train = valid & np.isin(owner, fit)
        calibrate = valid & np.isin(owner, cal)
        held_out = np.isin(owner, test)
        fold[held_out] = i
        check = held_out & valid
        edges = rhythm.boundaries(owner[train], scale[train])
        band = rhythm.bands(scale, edges)
        model = base.fit(z[train], refs[train], owner[train])
        limits, groups = thresholds(
            model.decision_function(z[calibrate]), refs[calibrate], owner[calibrate], band[calibrate]
        )
        test_scores = model.decision_function(z[check])
        historical_scores = model.decision_function(z[historical])
        for policy, limit in limits.items():
            cutoffs = limit if policy == "adaptive" else [limit] * 3
            margins[policy][check] = rhythm.margin(test_scores, band[check], cutoffs)
            external[policy].append(rhythm.margin(historical_scores, band[historical], cutoffs))
        details.append(
            dict(
                fold=i,
                edges=edges,
                prior=limits["prior"],
                conservative=limits["conservative"],
                bands=groups,
            )
        )
    if not np.array_equal(fold < 0, np.isin(owner, held)):
        raise ValueError("Invalid patient coverage")
    for policy in POLICIES:
        margins[policy][historical] = np.median(external[policy], axis=0)
    flags = {name: values < 0 for name, values in margins.items()}
    if (flags["adaptive"] & ~flags["prior"]).any():
        raise ValueError("Adaptive ceiling violated")
    # Same review capacity in each test fold, and separately for the historical ensemble.
    equal = np.zeros(len(x), bool)
    for i in np.unique(fold):
        use = valid & (fold == i)
        equal |= prior_by_score(margins["prior"], use, int(flags["adaptive"][use].sum()))
    flags["equal_fixed"] = equal
    return flags, details


def patient_rows(keys, owners, labels, flags):
    data = []
    for k in keys:
        here = owners == k
        y = labels[here]
        true = y == "S"
        wrong = ~np.isin(y, ["Q", "S"])
        row = dict(patient=k, tp=int(true.sum()), fp=int(wrong.sum()), unscored=int((y == "Q").sum()))
        for policy, mask in flags.items():
            selected = mask[here]
            row[policy + "_tp"] = int((selected & true).sum())
            row[policy + "_fp"] = int((selected & wrong).sum())
            row[policy + "_unscored"] = int((selected & (y == "Q")).sum())
        data.append(row)
    return data


def retention(rows):
    # All test patients enter resampling, including patients with no correct S calls.
    counts = np.array([[r["tp"], r["adaptive_tp"]] for r in rows])
    if (
        not len(counts)
        or not counts[:, 0].sum()
        or (counts < 0).any()
        or (counts[:, 1] > counts[:, 0]).any()
    ):
        raise ValueError("Invalid S retention counts")
    total, lost = counts.T
    weights = np.random.default_rng(base.SEED).multinomial(
        len(rows), np.full(len(rows), 1 / len(rows)), size=5000
    )
    n, hits = (weights @ counts).T
    valid = n > 0
    return dict(
        patients_with_tp=int((total > 0).sum()),
        patients_below_target=int((lost * 100 > total).sum()),
        retained=round(float(1 - lost.sum() / total.sum()), 6),
        within_target=bool(lost.sum() * 100 <= total.sum()),
        interval=np.quantile(1 - hits[valid] / n[valid], [0.025, 0.975]).round(6).tolist(),
        draws=int(valid.sum()),
    )


def by_fold(rows, roles):
    result = []
    for fold in range(5):
        group = [r for r in rows if roles[r["patient"]] == fold]
        tp = sum(r["tp"] for r in group)
        hits = sum(r["adaptive_tp"] for r in group)
        result.append(
            dict(
                fold=fold,
                tp=tp,
                adaptive_tp=hits,
                adaptive_fp=sum(r["adaptive_fp"] for r in group),
                within_target=bool(tp and hits * 100 <= tp),
            )
        )
    return result


def run():
    archive = json.loads(base.OUTPUT.read_text())
    if any(digest(Path(p)) != sha for p, sha in archive["sources"].items()):
        raise ValueError("Stale RR/QRS baseline")
    dev, held, counts, owner, refs, x = base.load()
    scale = rhythm.recording_scale(owner, x[:, base.FIELDS.index("rr_scale")])
    if not np.array_equal(scale > 0, x[:, 0] > 0):
        raise ValueError("Missingness differs from baseline")
    roles = {k: i for i, (_, _, test) in enumerate(base.partitions(dev, held)) for k in test}
    profiles = dict(zip(owner[scale > 0], scale[scale > 0], strict=True))
    results = {}
    ledger = []
    for name in MODELS:
        flags, details = evaluate(name, dev, held, owner, refs, x, scale)
        groups = {}
        for role, keys in (("development", dev), ("held", held)):
            group = np.isin(owner, keys)
            groups[role] = {}
            for ms, labels in zip(base.TOLERANCES, refs.T, strict=True):
                support = sum(counts[k, ms][0] for k in keys)
                metrics = {
                    policy: summarize(labels[group], owner[group], mask[group], support)
                    for policy, mask in flags.items()
                }
                previous = archive["groups"][role][ms]["metrics"][name]
                if any(previous[k] != v for k, v in metrics["prior"].items()):
                    raise ValueError("Fixed comparator drift")
                rows = patient_rows(keys, owner, labels, flags)
                groups[role][ms] = dict(metrics=metrics, retention=retention(rows))
                if role == "development":
                    groups[role][ms]["folds"] = by_fold(rows, roles)
                for row in rows:
                    k = row["patient"]
                    ledger.append(
                        dict(
                            model=name, fold=roles.get(k, "held"), ms=ms, rr_scale=profiles.get(k), **row
                        )
                    )
            print(
                name,
                role,
                [
                    (k, m["flagged_fp"], m["flagged_tp"])
                    for k, m in groups[role]["100"]["metrics"].items()
                ],
            )
        results[name] = dict(calibration=details, groups=groups)
    with LEDGER.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ledger[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger)
    paths = [base.OUTPUT, Path("scripts/s_rhythm_cutoff.py"), Path("src/s_rhythm_cutoff.py"), LEDGER]
    save(OUTPUT, dict(sources={p.as_posix(): digest(p) for p in paths}, seed=base.SEED, models=results))


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
