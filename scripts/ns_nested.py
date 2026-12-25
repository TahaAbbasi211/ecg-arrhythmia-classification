"""Patient-nested selection of a common N/S rule with a refitted upstream stack."""

import argparse
from itertools import combinations
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ns_train import data
from scripts.ns_select import choose
from scripts.r_train import fit as fit_peak
from scripts.s_guard import aggregate
from scripts.s_select import counts
from scripts.s_study import development_data
from src.ns_decision import combine, revise
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from src.ns_rhythm import WIDTHS, fit_model, weighted_fit
from src.research import CFG, REPORT, RUN, save


def partition(d, held):
    test = np.isin(d["fold"], held)
    if set(d["id"][test]) & set(d["id"][~test]):
        raise ValueError("Overlapping folds")
    return test


def upstream(d, raw, z, ds, test):
    # Refit on DS1 subjects outside both held folds for both validation databases.
    ds_ids = np.unique(d["id"][~test])
    train = np.isin(ds["g"], [int(k.split("-")[1]) for k in ds_ids if k.startswith("mitdb-")])
    train &= ds["y"] < 3
    y = ds["y"][train]
    model = weighted_fit(
        HistGradientBoostingClassifier(**CFG["model"], random_state=CFG["seed"]),
        ds["x"][train],
        y,
        compute_sample_weight("balanced", y),
    )
    base = (model.predict_proba(raw[test]) * CFG["weights"][:3]).argmax(1)
    peak = fit_peak(z[~test], d["y"][~test])
    risk = peak.predict_proba(z[test])[:, 1]
    remove = (base == 1) & (risk >= 0.5) & (z[test, 27] <= 0.2)
    return base, remove


def inner(pairs):
    d = data()
    x = np.load(RUN / "ns-x.npy", mmap_mode="r")
    y = d["y"]
    with np.load(RUN / "p-development.npz") as archive:
        raw = archive["x"]
    z = np.load(RUN / "r-input.npy")
    ds = development_data()
    # One fit per unordered validation pair supplies both directions.
    for left, right in pairs:
        test = partition(d, [left, right])
        tr = (~test) & (y < 2)
        scores = {}
        for name, width in WIDTHS.items():
            m = fit_model(x[tr, :width], y[tr], d["id"][tr])
            scores[name] = m.predict_proba(x[test, :width])[:, 1]
            print(left, right, name, flush=True)
        base, remove = upstream(d, raw, z, ds, test)
        np.savez(
            RUN / f"ns-inner-{left}-{right}.npz",
            score=combine(scores)["consensus"],
            base=base,
            remove=remove,
        )


def check():
    d = data()
    x = np.load(RUN / "ns-x.npy", mmap_mode="r")
    y = d["y"]
    domain = np.char.startswith(d["id"], "incartdb-").astype(int)
    outer = combine({name: np.load(RUN / f"ns-{name}.npy") for name in WIDTHS})["consensus"]
    pred = d["scores"].argmax(1)
    z = np.load(RUN / "r-input.npy")
    removed = (pred == 1) & (np.load(RUN / "r-shape.npy") >= 0.5) & (z[:, 27] <= 0.2)
    if np.any(y[removed] != 5):
        raise ValueError("Peak filter changed")
    cand = pred.copy()
    rows = []
    for i in range(4):
        test = partition(d, [i])
        scores = np.full(len(y), np.nan)
        base = np.full(len(y), -1)
        remove = np.zeros(len(y), bool)
        for j in range(4):
            if i == j:
                continue
            both = partition(d, [i, j])
            with np.load(RUN / f"ns-inner-{min(i, j)}-{max(i, j)}.npz") as pair:
                for target, key in ((scores, "score"), (base, "base"), (remove, "remove")):
                    target[d["fold"] == j] = pair[key][~test[both]]
        if not np.isfinite(scores[~test]).all() or not (base[test] == -1).all():
            raise ValueError("Invalid inner partition")
        rule = choose(base[~test], remove[~test], scores[~test], x[~test], y[~test], domain[~test])
        if rule is not None:
            cand[test] = revise(pred[test], removed[test], outer[test], x[test], rule["setting"])
        changed = test & (pred != cand)
        rows.append(
            dict(
                fold=i,
                subjects=np.unique(d["id"][test]),
                rule=rule,
                corrected_by_truth=np.bincount(y[changed], minlength=6),
            )
        )
        print(i, rule, rows[-1]["corrected_by_truth"], flush=True)
    groups = {}
    for key in np.unique(d["id"]):
        m = (d["id"] == key) & ~removed
        missed = d["missed"][d["subjects"] == key].sum(0)
        groups[key] = {
            name: counts(y[m], p[m], missed) for name, p in (("reference", pred), ("candidate", cand))
        }
    result = aggregate(groups)
    result["folds"] = rows
    save(REPORT / "ns-nested.json", result)


if __name__ == "__main__":
    pairs = list(combinations(range(4), 2))
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fit-pairs", nargs="+", choices=range(len(pairs)), type=int)
    group.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(1):
        if not args.check_only:
            inner([pairs[i] for i in args.fit_pairs] if args.fit_pairs else pairs)
        if not args.fit_pairs:
            check()
