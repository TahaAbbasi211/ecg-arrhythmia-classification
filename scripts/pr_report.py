"""Audit residual V decisions with fixed peak matching and patient-clustered comparisons."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scripts.br_freeze import data
from scripts.br_report import apply_moves, measure, regressions
from scripts.dro_report import read
from scripts.p_external import patient_map
from scripts.pr_cache import path, limits
from scripts.pr_freeze import protocol, unit
from scripts.pv_report import performance, paired
from scripts.qv_cache import keys
from scripts.qv_temporal import RHYTHM, REPLICATION
from scripts.verify_assets import digest
from src.beat_protection import protected
from src.p_rhythm import revise
from src.research import REPORT, save

MODES = ("full", "no_pre_gate", "no_context_gate", "no_rank")
TOLERANCES = ("36", "54")


@lru_cache(None)
def historical():
    return read("br-records")


def record(item):
    db, key = item
    z, keep, row = data(db, key)
    prior = protected(row["base"], keep, row["x"], z, limits())
    with np.load(path(db, key)) as cache:
        np.testing.assert_array_equal(row["p"], cache["p"])
        np.testing.assert_array_equal(prior, cache["prior"])
        idx, f = cache["idx"], cache["f"]
        np.testing.assert_array_equal(z[idx], cache["z"])
    cfg = read("pr-frozen")
    calls = {name: revise(prior, keep, idx, f, z[idx], cfg["limits"], name) for name in MODES}
    baseline = dict(prior=prior, **calls)
    results = {}
    for t in TOLERANCES:
        # Measure all calls against the same QRS decision. Subtract the prior
        # moves only after checking that no earlier correction is reversed.
        scored = measure(row, keep, baseline, int(t))
        if db in historical():
            parent = historical()[db][key][t]
            np.testing.assert_array_equal(scored["before"], parent["before"])
            np.testing.assert_array_equal(scored["prior"], parent["protected"])
        if "prior_outside" in scored:
            raise ValueError("Earlier change outside reference coverage")
        r = dict(before=apply_moves(scored["before"], scored["prior"]), prior=scored["prior"])
        for name in MODES:
            diff = scored[name] - scored["prior"]
            if np.any(diff < 0) or not np.array_equal(calls[name][prior != 2], prior[prior != 2]):
                raise ValueError("Changed prior corrections")
            r[name] = diff
            if name + "_outside" in scored:
                r[name + "_outside"] = scored[name + "_outside"]
        results[t] = r
    return db, key, results


def aggregate(rows):
    a = np.stack([r["before"] for r in rows.values()])
    prior = np.stack([r["prior"] for r in rows.values()])
    touched = (prior[:, 0, 0] + prior[:, 1, 1]) > 0
    stats = dict(
        units=len(a),
        before=performance(a),
        v_true=int(a[:, 2, 2].sum()),
        baseline_coverage=int(touched.sum()),
        n_as_v=int(a[:, 0, 2].sum()),
        s_as_v=int(a[:, 1, 2].sum()),
    )
    for name in MODES:
        delta = np.stack([r[name] for r in rows.values()])
        b = apply_moves(a, delta)
        corrected = delta[:, 0, 0] + delta[:, 1, 1]
        new = corrected > 0
        extra = int(sum(np.sum(r.get(name + "_outside", 0)) for r in rows.values()))
        wrong = int(delta.sum() - corrected.sum()) + extra
        after = dict(
            **performance(b),
            **paired(a, b),
            coverage=int((touched | new).sum()),
            additional=int((~touched & new).sum()),
            largest=int(corrected.max()),
            corrected=int(corrected.sum()),
            wrong=wrong,
            moves=delta.sum(0),
            outside=extra,
            n_as_v=int(b[:, 0, 2].sum()),
            s_as_v=int(b[:, 1, 2].sum()),
            regressions=int(regressions(a, b).sum()),
        )
        stats[name] = after
    return stats


def patient_results(archive, dbs, links):
    totals = {}
    for t in TOLERANCES:
        merged = {}
        for d, ids in dbs.items():
            for k in ids:
                patient = unit(d, links[k] if d == "edb" else k)
                target = merged.setdefault(patient, {})
                for field, v in archive[d][k][t].items():
                    target[field] = target.get(field, 0) + np.asarray(v, dtype=np.int64)
        totals[t] = aggregate(merged)
    return totals


def report(archive, cfg):
    links = patient_map(keys("edb"))
    groups = cfg["protocol"]["groups"]
    external = groups["external"]
    windows = {d: list(archive[d]) for d in (RHYTHM.name, REPLICATION.name)}
    cohorts = {
        **groups,
        "external_af": {k: v for k, v in external.items() if k not in ("svdb", "edb")},
        "external_svdb": {"svdb": external["svdb"]},
        "external_edb": {"edb": external["edb"]},
        "temporal": windows,
        **{d: {d: v} for d, v in windows.items()},
    }
    ids = {k for items in cohorts["external_af"].values() for k in items}
    cohorts["temporal_held"] = {d: sorted(ids) for d in windows}
    summary = {name: patient_results(archive, dbs, links) for name, dbs in cohorts.items()}
    audits = {}
    for t in TOLERANCES:
        rows = {(d, k): r[t] for d, records in archive.items() for k, r in records.items()}
        audits[t] = aggregate(rows)
    return dict(
        frozen=digest(REPORT / "pr-frozen.json"),
        replication=digest(REPLICATION.manifest),
        records=digest(REPORT / "pr-records.json"),
        windows=audits,
        patients=summary,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    cfg = read("pr-frozen")
    if cfg["protocol"] != protocol() or read("br-summary")["records"] != digest(
        REPORT / "br-records.json"
    ):
        raise ValueError("Changed protocol or parent archive")
    jobs = [
        (d, k) for cohort in cfg["protocol"]["groups"].values() for d, ids in cohort.items() for k in ids
    ]
    jobs.extend((RHYTHM.name, k) for k in cfg["protocol"]["ids"])
    jobs.extend((REPLICATION.name, k) for k in cfg["protocol"]["ids"])
    archive = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for db, key, rows in pool.map(record, jobs, chunksize=4):
            archive.setdefault(db, {})[key] = rows
    if len(jobs) != sum(map(len, archive.values())):
        raise ValueError("Duplicate records")
    write_archive(archive)
    results = report(archive, cfg)
    save(REPORT / "pr-summary.json", results)
    for name, rows in results["patients"].items():
        s = rows["36"]
        r = s["full"]
        print(
            name,
            s["units"],
            s["before"]["false_v"],
            r["false_v"],
            r["moves"].tolist(),
            s["baseline_coverage"],
            r["coverage"],
            r["wrong"],
            r["regressions"],
        )


def write_archive(archive):
    # One line per recording keeps the two matching tolerances together.
    with (REPORT / "pr-records.json").open("w", encoding="utf-8") as file:
        file.write("{\n")
        for i, (db, records) in enumerate(archive.items()):
            if i:
                file.write(",\n")
            file.write("  " + json.dumps(db) + ": {\n")
            for j, (key, value) in enumerate(records.items()):
                if j:
                    file.write(",\n")
                raw = json.dumps(
                    value, default=lambda v: v.tolist(), allow_nan=False, separators=(",", ":")
                )
                file.write("    " + json.dumps(key) + ": " + raw)
            file.write("\n  }")
        file.write("\n}\n")


if __name__ == "__main__":
    main()
