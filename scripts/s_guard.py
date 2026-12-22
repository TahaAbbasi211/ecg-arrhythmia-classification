"""Nested DS1 selection of a conservative, bounded second opinion."""

import numpy as np
from scripts.s_select import counts, qualifies, summary
from scripts.s_study import development_data
from scripts.s_validate import paired
from scripts.train_v3 import DS1
from src.metrics import metrics
from src.research import CFG, REPORT, RUN, save


def bounded(pred, setting):
    """Original label, original S/(N+S) weighted score and rhythm score."""
    labels, base, rhythm = pred.T
    result = labels.astype(int)
    if setting is None:
        return result
    low, high, threshold = setting
    if not (0 < low < 0.5 < high < 1 and 0 < threshold < 1):
        raise ValueError("Invalid operating point")
    # Keep confident original decisions. Require agreement with a minimum
    # original S score before promoting any N to S.
    result[(labels == 0) & (base >= low) & (rhythm >= threshold)] = 1
    result[(labels == 1) & (base <= high) & (rhythm < threshold)] = 0
    return result


def choose(pred, y, missed):
    reference = summary(counts(y, bounded(pred, None), missed))
    eligible = []
    for low in (0.05, 0.1, 0.2, 0.3):
        for high in (0.7, 0.85, 0.95):
            for threshold in (0.4, 0.5, 0.6, 0.7, 0.8):
                setting = (low, high, threshold)
                report = summary(counts(y, bounded(pred, setting), missed))
                if qualifies(reference, report):
                    eligible.append((report["full"]["S_f1"], setting))
    return max(eligible)[1] if eligible else None


def nested():
    data = development_data()
    dy, dg = data["dy"], data["dg"]
    with np.load(RUN / "s-outer.npz") as folds:
        pred, outer = folds["pred"], folds["fold"]
    cand = np.full(len(dy), -1)
    ref = bounded(pred, None)
    log = []
    for i in range(4):
        test = outer == i
        patients = np.unique(dg[test])
        if set(patients) & set(dg[~test]):
            raise ValueError("Outer patient overlap")
        with np.load(RUN / f"s-inner-{i}.npz") as inner:
            np.testing.assert_array_equal(inner["fold"] == -1, test)
            ids = inner["fold"]
            inner_patients = [np.unique(dg[ids == j]) for j in range(3)]
            if sum(map(len, inner_patients)) != len(np.unique(dg[~test])):
                raise ValueError("Inner patient overlap")
            train_misses = data["missed"][~np.isin(DS1, patients)].sum(0)
            setting = choose(inner["pred"][~test], dy[~test], train_misses)
        cand[test] = bounded(pred[test], setting)
        log.append(dict(outer=patients, inner=inner_patients, selected=setting))
    np.testing.assert_array_equal(ref == 2, cand == 2)
    if (cand < 0).any():
        raise ValueError("Missing validation rows")
    groups = {}
    for i, k in enumerate(DS1):
        idx = dg == k
        groups[str(k)] = {
            name: counts(dy[idx], p[idx], data["missed"][i])
            for name, p in (("reference", ref), ("candidate", cand))
        }
    result = aggregate(groups)
    result["folds"] = log
    result["final_setting"] = choose(pred, dy, data["missed"].sum(0))
    save(REPORT / "s-nested.json", result)
    print(result["passed"], result["final_setting"], log)


def aggregate(groups):
    cms = {
        name: {mode: sum(row[name][mode] for row in groups.values()) for mode in ("matched", "full")}
        for name in ("reference", "candidate")
    }
    result = dict(
        patients=len(groups), passed=qualifies(summary(cms["reference"]), summary(cms["candidate"]))
    )
    for mode in ("matched", "full"):
        result[mode] = {name: metrics(values[mode]) for name, values in cms.items()}
        result[mode]["delta_f1_95"] = paired(
            *[[r[k][mode] for r in groups.values()] for k in cms], draws=CFG["bootstrap"]
        )
    result["by_patient"] = groups
    return result


if __name__ == "__main__":
    nested()
