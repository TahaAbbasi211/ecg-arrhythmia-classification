"""Evaluate beat overrides on fixed protected timelines, including all missed references."""

from pathlib import Path
import numpy as np
from scripts.br_freeze import data, protocol
from scripts.dro_report import read
from scripts.evaluate_ds2 import match_peaks_1to1
from scripts.p_external import patient_map
from scripts.pv_base import events
from scripts.pv_report import performance, paired
from scripts.qv_cache import keys
from scripts.qv_freeze import annotated
from scripts.qv_temporal import CHECK
from scripts.verify_assets import digest
from src.beat_reclassification import reclassify
from src.beat_protection import protected
from src.research import REPORT, save


def measure(row, keep, predictions, tolerance):
    p, times, labels = row["p"][keep], row["times"], row["labels"]
    y = np.full(len(p), 5, int)
    for i, j in match_peaks_1to1(times, p, tolerance=tolerance):
        y[i] = labels[j]
    if tolerance == 36:
        np.testing.assert_array_equal(y, row["y"][keep])
    missed = np.bincount(labels, minlength=5)[:4] - np.bincount(y, minlength=6)[:4]
    valid = (y != 5) | annotated(p, times)
    base = row["base"][keep]
    result = {"before": events(y[valid], base[valid], missed)}
    for name, pred in predictions.items():
        diff = pred != row["base"]
        if (diff & (~keep | (row["base"] != 2) | ~np.isin(pred, [0, 1]))).any():
            raise ValueError("Invalid override")
        changed = diff[keep]
        moves = np.bincount(2 * y[changed] + pred[keep][changed], minlength=12).reshape(6, 2)
        if (changed & ~valid).any():
            # Preserve the count of extra relabels outside annotation coverage.
            outside = np.bincount(pred[keep][changed & ~valid], minlength=2)
            result[name + "_outside"] = outside
            moves[5] -= outside
        result[name] = moves
    return result


def apply_moves(before, moves):
    cm = before.copy()
    delta = moves.copy()
    delta[..., 4, :] = 0
    cm[..., :2] += delta
    cm[..., 2] -= delta.sum(-1)
    if (cm < 0).any():
        raise ValueError("Too many reclassifications")
    return cm


def regressions(a, b):
    # Compare exact integer fractions, including classes with no predictions.
    bad = b[:, 2, 2] < a[:, 2, 2]
    for k in (0, 1, 3):
        at, bt = a[:, k, k], b[:, k, k]
        ar, br = a[:, k].sum(1), b[:, k].sum(1)
        ap, bp = a[:, :, k].sum(1), b[:, :, k].sum(1)
        bad |= (bt * ar < at * br) | (bt * ap < at * bp) | (bt * (ar + ap) < at * (br + bp))
    return bad


def summarize(rows):
    a = np.stack([r["before"] for r in rows.values()])
    out = dict(
        before=performance(a),
        records=len(a),
        baseline_v=int(a[:, 2, 2].sum()),
        n_as_v=int(a[:, 0, 2].sum()),
        s_as_v=int(a[:, 1, 2].sum()),
    )
    for name in ("initial", "protected", "timing_only"):
        moves = np.stack([r[name] for r in rows.values()])
        b = apply_moves(a, moves)
        diff = (a[:, :, 2] - b[:, :, 2]).sum(1)
        out[name] = dict(
            **performance(b),
            **paired(a, b),
            moves=moves.sum(0),
            outside=int(sum(np.sum(r.get(name + "_outside", 0)) for r in rows.values())),
            largest=int(diff.max()),
            regressions=int(regressions(a, b).sum()),
            n_as_v=int(b[:, 0, 2].sum()),
            s_as_v=int(b[:, 1, 2].sum()),
        )
    return out


def evaluate(db, key, limits, tolerances):
    z, keep, row = data(db, key)
    base, x = row["base"], row["x"]
    # Preserve anchor and timing requirements for the ablation, drop shape and dispersion.
    timing = z.copy()
    timing[:, 1:4] = 0
    pred = dict(
        initial=reclassify(base, keep, z, limits),
        protected=protected(base, keep, x, z, limits),
        timing_only=protected(base, keep, x, timing, limits),
    )
    return {str(t): measure(row, keep, pred, t) for t in tolerances}


def pooled(archive, datasets, mapping, tolerance):
    """Collapse repeat recordings before drawing bootstrap samples."""
    patients = {}
    for db, ids in datasets.items():
        for key in ids:
            row = archive[db][key][tolerance]
            merged = patients.setdefault(mapping.get(key, key), {})
            for name, value in row.items():
                merged[name] = merged.get(name, 0) + np.asarray(value)
    return summarize(patients)


def main():
    cfg = read("br-frozen")
    if cfg["protocol"] != protocol() or read("qv-summary")["records"] != digest(
        REPORT / "qv-records.json"
    ):
        raise ValueError("Changed inputs or rules")
    old = read("qv-records")
    ids = {}
    for cohort in cfg["protocol"]["groups"].values():
        for db, subset in cohort.items():
            ids.setdefault(db, []).extend(subset)
    ids[CHECK.name] = keys(CHECK.name)
    ids["edb"] = keys("edb")
    archive, summary = {}, {}
    for db, subset in ids.items():
        if sorted(subset) != sorted(keys(db)):
            raise ValueError("Incomplete cohort")
        rows = {k: evaluate(db, k, cfg["limits"], cfg["protocol"]["tolerances"]) for k in subset}
        if db in old:
            for k, r in rows.items():
                np.testing.assert_array_equal(
                    r["36"]["before"], old[db][k]["results"]["protected"]["annotated"]
                )
        archive[db] = rows
        summary[db] = {
            t: summarize({k: r[t] for k, r in rows.items()}) for t in next(iter(rows.values()))
        }
        s = summary[db]["36"]
        print(
            db,
            s["before"]["false_v"],
            s["protected"]["false_v"],
            s["protected"]["moves"].tolist(),
            s["protected"]["regressions"],
            flush=True,
        )
    groups = {
        "separate": (cfg["protocol"]["groups"]["separate"], {}),
        "edb": ({"edb": ids["edb"]}, patient_map(ids["edb"])),
    }
    patient_results = {
        name: {t: pooled(archive, subsets, mapping, t) for t in ("36", "54")}
        for name, (subsets, mapping) in groups.items()
    }
    save(REPORT / "br-records.json", archive)
    save(
        REPORT / "br-summary.json",
        dict(
            frozen=digest(REPORT / "br-frozen.json"),
            records=digest(REPORT / "br-records.json"),
            safeguard=digest(Path("src/beat_protection.py")),
            confirmation=digest(CHECK.manifest),
            european=digest(Path("configs/edb.json")),
            patients=patient_results,
            cohorts=summary,
        ),
    )


if __name__ == "__main__":
    main()
