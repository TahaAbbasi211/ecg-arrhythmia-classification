"""Compare aligned and unaligned donor decisions on the extended fusion baseline."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.cpa_cache import group, cache, historical
from src.ccm import KEEP, CHANGE
from scripts.cpa_data import items as external, manifest
from scripts.cpa_train import protocol
from scripts.rbf_single import items as controls
from scripts.rbf_report import cohorts as previous_cohorts
from src.cpa import evaluate, MODES
from scripts.tg_report import write
from scripts.pv_report import performance
from scripts.svc_report import after, summarize, TOLERANCES
from scripts.verify_assets import digest
from src.research import REPORT, save


@lru_cache(None)
def settings():
    cfg = read("cpa-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed inputs")
    baseline = read("rbf-records")
    extension = read("rbf-followup")
    return cfg, baseline, extension


def record(item):
    d, k = item
    cfg, baseline, extension = settings()
    with np.load(cache(*item)) as f:
        row = dict(f)
    a = row
    prior, keep, idx = a["prior"], a["keep"], a["idx"]
    policies, s = evaluate(a, group(item), cfg)
    y = row["y"][idx]
    decisions = []
    for j in np.flatnonzero(s["eligible"]):
        decisions.append(
            dict(
                peak=int(row["p"][idx[j]]),
                before=a["score"][j],
                after=s["probabilities"][j],
                ood=s["ood"][j],
                reliability=s["reliability"][j],
                benefit=s["benefit"][j],
                limit=s["limit"][j],
                route=int(s["route"][j]),
                anchor=bool(s["anchor"][j]),
                verified=bool(s["verified"][j]),
                reference=int(y[j]),
            )
        )
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        if item in controls():
            src = extension["controls"][k][t]
            np.testing.assert_array_equal(
                before, after(np.asarray(src["before"]), np.asarray(src["extended"]))
            )
        elif d != "icentia":
            src = baseline[d][k][t]
            extra = extension["extras"].get(d + "/" + k, {}).get("reference", [])
            moves = np.asarray(src["full"]) + np.bincount(extra, minlength=6)
            np.testing.assert_array_equal(before, after(np.asarray(src["before"]), moves))
            if len(idx) != src["candidates"] - moves.sum() - src.get("full_outside", 0):
                raise ValueError("Changed prior grid")
            if t == "36" and (y == 1).sum() != src["candidate_s"] - moves[1]:
                raise ValueError("Changed reference labels")
        result = dict(before=before, candidates=len(idx))
        if t == "36":
            ood = s["ood"] > 1
            result.update(
                candidate_s=int((y == 1).sum()),
                ood=int(ood.sum()),
                ood_s=int((ood & (y == 1)).sum()),
                eligible=int(s["eligible"].sum()),
            )
        for mode, calls in policies.items():
            delta = measured[mode] - measured["parent"]
            changed = calls != prior
            if (
                (delta < 0).any()
                or delta[:, 0].any()
                or (changed & (~keep | (prior != 2) | (calls != 1))).any()
            ):
                raise ValueError("Invalid change")
            result[mode] = delta[:, 1]
            if mode == "full":
                selected = changed[idx]
                result[mode + "_costs"] = np.array(
                    [s["keep_cost"][selected].sum(), s["change_cost"][selected].sum()]
                )
            outside = int(changed.sum() - delta.sum())
            if outside:
                result[mode + "_outside"] = outside
        out[t] = result
    return d, k, out, decisions if d != "icentia" else []


def summary(archive, items, t):
    rows = {(d, k): archive[d][k][t] for d, k in items}
    pooled = {}
    for (d, k), r in rows.items():
        dest = pooled.setdefault(group((d, k)), {})
        for name, value in r.items():
            dest[name] = dest.get(name, 0) + np.asarray(value)
    a = np.stack([r["before"] for r in rows.values()])
    out = dict(
        windows=len(rows),
        subjects=len(pooled),
        with_errors=sum(int(r["before"][1, 2] > 0) for r in pooled.values()),
        candidates=sum(r["candidates"] for r in rows.values()),
        with_candidates=sum(int(r["candidates"] > 0) for r in pooled.values()),
        before=dict(
            **performance(a),
            v_true=int(a[:, 2, 2].sum()),
            s_as_v=int(a[:, 1, 2].sum()),
            v_as_s=int(a[:, 2, 1].sum()),
        ),
    )
    for m in MODES:
        stats = summarize(pooled, m)
        stats["window_regressions"] = summarize(rows, m)["regressions"]
        counts = stats["moves"].copy()
        counts[5] += stats["outside"]
        stats["observed_saving"] = float(counts @ (KEEP - CHANGE))
        if m == "full":
            costs = np.stack([r[m + "_costs"] for r in rows.values()]).sum(0)
            stats["expected_costs"] = costs
            stats["expected_saving"] = float(costs[0] - costs[1])
        out[m] = stats
    if t == "36":
        for name in ("candidate_s", "ood", "ood_s", "eligible"):
            out[name] = sum(r[name] for r in rows.values())
        out["with_candidate_s"] = sum(int(r["candidate_s"] > 0) for r in pooled.values())
        if not out["full"]["correct"] <= out["candidate_s"] <= out["before"]["s_as_v"]:
            raise ValueError("Inconsistent S recovery")
        out["beneficiaries"] = {
            name: int(row["full"][1]) for name, row in pooled.items() if row["full"][1]
        }
    return out


def cohorts():
    result = previous_cohorts()
    result["single_control"] = controls()
    result["icentia"] = external()
    records = manifest()
    for arm in ("first", "second"):
        result[arm] = [i for i in external() if records[i[1]]["arm"] == arm]
    for label in ("S", "V"):
        result["icentia_" + label] = [i for i in external() if records[i[1]]["stratum"] == label]
    return result


def population():
    return historical() + external()


def report(archive):
    if sorted((d, k) for d, rows in archive.items() for k in rows) != sorted(population()):
        raise ValueError("Incomplete evaluation")
    return {
        key: {t: summary(archive, subset, t) for t in TOLERANCES} for key, subset in cohorts().items()
    }


if __name__ == "__main__":
    archive = {}
    decisions = {}
    with ProcessPoolExecutor(4) as pool:
        for d, k, row, v in pool.map(record, population(), chunksize=8):
            archive.setdefault(d, {})[k] = row
            if v:
                decisions[d + "/" + k] = v
    groups = report(archive)
    out = REPORT / "cpa-records.json"
    write(out, archive)
    sources = [
        out,
        REPORT / "cpa-frozen.json",
        REPORT / "rbf-records.json",
        *map(
            Path,
            [
                "scripts/cpa_report.py",
                "scripts/br_report.py",
                "scripts/svc_report.py",
                "scripts/pv_report.py",
            ],
        ),
    ]
    save(
        REPORT / "cpa-summary.json",
        dict(
            groups=groups,
            decisions=decisions,
            sources={path.as_posix(): digest(path) for path in sources},
        ),
    )
    for key, v in groups.items():
        a = v["36"]
        print(key, a["before"]["s_as_v"], a["full"]["moves"], a["full"]["helped"], a["full"]["wrong"])
