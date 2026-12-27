"""Audit morphology exclusions with matched references and tightly bracketed extras."""

import json
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.pv_base import HOLD
from scripts.pv_followup import FOLLOW
from scripts.pv_report import score, performance, paired
from scripts.qv_cache import keys
from scripts.qv_freeze import annotated, load, protocol
from scripts.qv_temporal import FINAL, CONFIRM
from scripts.verify_assets import digest
from src.peak_burst import sustained
from src.peak_risk import veto
from src.peak_validation import distance
from src.qrs_validation import evidence, exclude
from src.qrs_protection import revised
from src.research import REPORT, save


def views(p, times):
    return dict(
        annotated=annotated(p, times), near=distance(p, times) <= 720, full=np.ones(len(p), bool)
    )


def measure(row, cfg, model):
    p, base, x, q, times, labels = [row[k] for k in ("p", "base", "x", "q", "times", "labels")]
    ev = evidence(p, base, x, q, model)
    proposals = {"adaptive": ev["baseline"]}
    proposals["protected"] = ev["baseline"] | revised(ev, q, cfg["best"]["rule"])
    proposals["burst"] = ev["baseline"] | sustained(p, veto(base, x, model) & ~ev["baseline"])
    for mode in cfg["protocol"]["comparisons"]:
        if mode not in proposals:
            proposals[mode] = ev["baseline"] | exclude(ev, cfg["best"]["rule"], mode)
    original, y = score(p, base, times, labels)
    np.testing.assert_array_equal(y, row["y"])
    np.testing.assert_array_equal(original, row["cm"])
    masks = views(p, times)
    result = {}
    cached = {np.zeros(len(p), bool).tobytes(): original}
    for mode, mask in proposals.items():
        key = mask.tobytes()
        if key not in cached:
            cm, new_y = score(p[~mask], base[~mask], times, labels)
            np.testing.assert_array_equal(new_y, y[~mask])
            cached[key] = cm
        cm = cached[key]
        np.testing.assert_array_equal(cm[:4].sum(1), original[:4].sum(1))
        if (mask & (base != 2)).any():
            raise ValueError("Non-V exclusion")
        matrices = {}
        for view, area in masks.items():
            current = cm.copy()
            # Count all references and misses. Restrict only unmatched calls.
            outside = (~area) & (y == 5) & ~mask
            current[5] -= np.bincount(base[outside], minlength=7)
            if np.any(current < 0):
                raise ValueError("Invalid counts")
            matrices[view] = current
        result[mode] = dict(matrices, removed=np.bincount(y[mask & ~ev["baseline"]], minlength=6))
    return dict(refs=len(times), gaps=int((np.diff(times) > 720).sum()), results=result)


def report(rows, view):
    matrices = {
        k: np.stack([r["results"][k][view] for r in rows.values()])
        for k in next(iter(rows.values()))["results"]
    }
    ref = matrices["adaptive"]
    result = {}
    for mode, cm in matrices.items():
        removed = np.stack([r["results"][mode]["removed"] for r in rows.values()])
        delta = ref[:, 5, 2] - cm[:, 5, 2]
        unchanged = np.array_equal(ref[:, :, [0, 1, 3]], cm[:, :, [0, 1, 3]])
        stable = np.array_equal(ref[:, :4, 5], cm[:, :4, 5])
        lost = cm[:, 2, 2] < ref[:, 2, 2]
        result[mode] = dict(
            **performance(cm),
            **paired(ref, cm),
            newly_unmatched_removed=int(delta.sum()),
            outside_largest=int(delta.sum() - delta.max()),
            total_exclusions_by_truth=removed.sum(0),
            protected_nsf=unchanged,
            guard=bool(unchanged and stable and not lost.any() and not removed[:, :5].any()),
        )
    return result


def main():
    cfg = read("qv-frozen")
    spec = cfg["protocol"]
    if spec != protocol():
        raise ValueError("Changed inputs or decision rules")
    model = read("pv-risk")["model"]
    old = read("pv-records")
    archive, summary = {}, {}
    for db in (*spec["historical"], spec["test"], CONFIRM):
        rows = {}
        for key in keys(db):
            r = measure(load(db, key), cfg, model)
            if db in old:
                for mode in ("adaptive", "burst"):
                    for view in ("near", "full"):
                        np.testing.assert_array_equal(
                            r["results"][mode][view], old[db][key]["rows"][mode][view]
                        )
            rows[key] = r
        archive[db] = rows
        summary[db] = {view: report(rows, view) for view in spec["views"]}
        for k, r in summary[db]["annotated"].items():
            print(
                db,
                k,
                r["false_v"],
                r["unmatched_v"],
                r["benefit"],
                r["outside_largest"],
                r["total_exclusions_by_truth"],
                r["guard"],
                flush=True,
            )
    # Collapse repeated half-hours before bootstrapping earlier AF identifiers.
    combined = {}
    for db in spec["historical"]:
        for key, r in archive[db].items():
            name = (HOLD if db == FOLLOW else db) + "-" + key
            if name not in combined:
                combined[name] = dict(results={m: dict(v) for m, v in r["results"].items()})
            else:
                for mode, values in r["results"].items():
                    for k, v in values.items():
                        combined[name]["results"][mode][k] = combined[name]["results"][mode][k] + v
    n_hits = sum(
        rows["annotated"]["combined"]["newly_unmatched_removed"]
        for db, rows in summary.items()
        if db in spec["historical"]
    )
    if n_hits != cfg["best"]["hits"]:
        raise ValueError("Changed calibration outcomes")
    summary["historical"] = {view: report(combined, view) for view in spec["views"]}
    path = REPORT / "qv-records.json"
    path.write_text(
        json.dumps(archive, default=lambda v: v.tolist(), allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf8",
    )
    save(
        REPORT / "qv-summary.json",
        dict(
            frozen=digest(REPORT / "qv-frozen.json"),
            followup=dict(
                test=CONFIRM,
                mode="protected",
                manifest=digest(FINAL.manifest),
                rule=digest(Path("src/qrs_protection.py")),
            ),
            records=digest(path),
            historical_units=len(combined),
            cohorts=summary,
        ),
    )


if __name__ == "__main__":
    main()
