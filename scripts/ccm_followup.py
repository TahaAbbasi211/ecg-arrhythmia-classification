"""Paired automatic changes and probability reliability on identical residual grids."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.ccm_cache import group, cache, items, build
from src.ccm import KEEP, CHANGE
from scripts.ccm_repeat import manifest, FILE, eligible, SCREEN, third, second, FIRST
import json
from scripts.ccm_external import eligible as third_sample
from scripts.ccm_train import protocol
from scripts.ccm_report import cohorts as previous_cohorts, reliability
from scripts.mar_calibration import SEED, DRAWS
from src.ccm_policy import SCORES
from src.ccm_guard import evaluate, MODES
from scripts.tg_report import write
from scripts.pv_report import performance
from scripts.svc_report import summarize, TOLERANCES
from scripts.verify_assets import digest
from src.research import REPORT, save


@lru_cache(None)
def settings():
    cfg = read("ccm-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed inputs")
    return cfg, read("ccm-records")


def record(item):
    d, k = item
    cfg, baseline = settings()
    with np.load(cache(*item)) as f:
        row = dict(f)
    prior, keep, idx = row["prior"], row["keep"], row["idx"]
    policies, s = evaluate(row, group(item), cfg)
    y = row["y"][idx]
    values = np.column_stack([y, *[s[name] for name in SCORES], s["uncalibrated"], s["probabilities"]])
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        if k in baseline[d]:
            src = baseline[d][k][t]
            np.testing.assert_array_equal(before, src["before"])
            if len(idx) != src["candidates"]:
                raise ValueError("Changed prior grid")
        result = dict(before=before, candidates=len(idx))
        if t == "36":
            result["candidate_s"] = int((y == 1).sum())
            if k in baseline[d] and result["candidate_s"] != src["candidate_s"]:
                raise ValueError("Changed labels")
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
            if mode != "plain":
                selected = changed[idx]
                result[mode + "_costs"] = np.array(
                    [s["keep_cost"][selected].sum(), s["change_cost"][selected].sum()]
                )
            outside = int(changed.sum() - delta.sum())
            if outside:
                result[mode + "_outside"] = outside
        out[t] = result
        if k in baseline[d]:
            np.testing.assert_array_equal(result["original"], src["full"])
    return d, k, out, values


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
        if m != "plain":
            costs = np.stack([r[m + "_costs"] for r in rows.values()]).sum(0)
            stats["expected_costs"] = costs
            stats["expected_saving"] = float(costs[0] - costs[1])
        out[m] = stats
    if t == "36":
        out["candidate_s"] = sum(r["candidate_s"] for r in rows.values())
        out["with_candidate_s"] = sum(int(r["candidate_s"] > 0) for r in pooled.values())
        if not out["full"]["correct"] <= out["candidate_s"] <= out["before"]["s_as_v"]:
            raise ValueError("Inconsistent S recovery")
        out["beneficiaries"] = {
            name: int(row["full"][1]) for name, row in pooled.items() if row["full"][1]
        }
    return out


def cohorts():
    result = previous_cohorts()
    records = manifest()
    previous = {
        v["hashes"]["dat"]
        for sample in (json.loads(FIRST.read_text())["records"], second(), third())
        for v in sample.values()
    }
    new = {v["hashes"]["dat"] for v in records.values()}
    if len(new) != len(records) or previous & new:
        raise ValueError("Duplicate waveform")
    for suffix in ("", "_S", "_V"):
        result["third" + suffix] = result.pop("fresh" + suffix)
    result["fresh"] = eligible()
    for arm in ("S", "V"):
        result["fresh_" + arm] = [i for i in eligible() if records[i[1]]["sample"] == arm]
    return result


def report(archive):
    if sorted((d, k) for d, rows in archive.items() for k in rows) != sorted(
        items() + third_sample() + eligible()
    ):
        raise ValueError("Incomplete evaluation")
    return {
        key: {t: summary(archive, subset, t) for t in TOLERANCES} for key, subset in cohorts().items()
    }


if __name__ == "__main__":
    archive = {}
    values = {}
    with ProcessPoolExecutor(4) as pool:
        import time
        from scripts.sme_cache import cache as previous

        end = time.monotonic() + 1200
        while not SCREEN.exists() or not all(previous(*i).exists() for i in eligible()):
            if time.monotonic() > end:
                raise RuntimeError("Missing validation waveforms")
            time.sleep(5)
        list(pool.map(build, eligible()))
        for d, k, row, v in pool.map(record, items() + third_sample() + eligible(), chunksize=8):
            archive.setdefault(d, {})[k] = row
            values[d, k] = v
    groups = report(archive)
    metrics = {
        key: reliability(values, subset) for key, subset in cohorts().items() if key.startswith("fresh")
    }
    out = REPORT / "ccm-followup-records.json"
    write(out, archive)
    sources = [
        out,
        REPORT / "ccm-frozen.json",
        FILE,
        SCREEN,
        REPORT / "ccm-records.json",
        REPORT / "ccm-summary.json",
        Path("src/ccm_guard.py"),
        Path("scripts/ccm_followup.py"),
        Path("scripts/ccm_repeat.py"),
        Path("scripts/ccm_external.py"),
        Path("scripts/ccm_report.py"),
        Path("src/ccm_policy.py"),
        Path("scripts/sme_external.py"),
        Path("scripts/sme_report.py"),
        Path("src/sme_policy.py"),
        Path("scripts/hba_external.py"),
        Path("scripts/hba_report.py"),
        Path("src/hba_policy.py"),
        Path("scripts/tcr_report.py"),
        Path("scripts/mar_calibration.py"),
        Path("scripts/br_report.py"),
        Path("scripts/svc_report.py"),
    ]
    save(
        REPORT / "ccm-followup.json",
        dict(
            groups=groups,
            excluded=sorted(set(manifest()) - {k for d, k in eligible()}),
            reliability=metrics,
            seed=SEED,
            draws=DRAWS,
            sources={path.as_posix(): digest(path) for path in sources},
        ),
    )
    for key, v in groups.items():
        a = v["36"]
        print(key, a["before"]["s_as_v"], a["full"]["moves"], a["full"]["helped"], a["full"]["wrong"])
