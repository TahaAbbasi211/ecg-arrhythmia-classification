"""Paired automatic changes and probability reliability on identical residual grids."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.lsb_cache import group, cache, items, build
from src.ccm import KEEP, CHANGE, LABELS
from scripts.lsb_mgh import manifest, FILE
from scripts.lsb_mgh import SCREEN, eligible
from scripts.lsb_train import protocol
from scripts.ccm_followup import cohorts as previous_cohorts
from scripts.mar_calibration import evaluate as calibration, SEED, DRAWS
from src.lsb import evaluate, MODES
from scripts.lsb_stdb import items as controls

from scripts.tg_report import write
from scripts.pv_report import performance
from scripts.svc_report import after, summarize, TOLERANCES
from scripts.verify_assets import digest
from src.research import REPORT, save

SCORES = ("previous", "shift", "updated")


@lru_cache(None)
def settings():
    cfg = read("lsb-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed inputs")
    return cfg, read("ccm-followup-records")


def record(item):
    d, k = item
    cfg, baseline = settings()
    with np.load(cache(*item)) as f:
        row = dict(f)
    prior, keep, idx = row["prior"], row["keep"], row["idx"]
    policies, s = evaluate(row, cfg)
    y = row["y"][idx]
    values = np.column_stack(
        [
            y,
            row["prob"][:, 1],
            s["adapted"][:, 1],
            s["probabilities"][:, 1],
            row["prob"],
            s["probabilities"],
        ]
    )
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        if k in baseline.get(d, {}):
            src = baseline[d][k][t]
            np.testing.assert_array_equal(
                before, after(np.asarray(src["before"]), np.asarray(src["full"]))
            )
            if len(idx) != src["candidates"] - sum(src["full"]) - src.get("full_outside", 0):
                raise ValueError("Changed prior grid")
        result = dict(before=before, candidates=len(idx))
        if t == "36":
            result["candidate_s"] = int((y == 1).sum())
            if k in baseline.get(d, {}) and result["candidate_s"] != src["candidate_s"] - src["full"][1]:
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
            if mode == "full":
                selected = changed[idx]
                result[mode + "_costs"] = np.array(
                    [s["keep_cost"][selected].sum(), s["change_cost"][selected].sum()]
                )
            outside = int(changed.sum() - delta.sum())
            if outside:
                result[mode + "_outside"] = outside
        out[t] = result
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
        if m == "full":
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
    for suffix in ("", "_S", "_V"):
        result["fourth" + suffix] = result.pop("fresh" + suffix)
    result["controls"] = controls()
    result["fresh"] = eligible()
    for arm in ("S", "V"):
        result["fresh_" + arm] = [i for i in eligible() if records[i[1]]["sample"] == arm]
    return result


def report(archive):
    if sorted((d, k) for d, rows in archive.items() for k in rows) != sorted(
        items() + eligible() + controls()
    ):
        raise ValueError("Incomplete evaluation")
    return {
        key: {t: summary(archive, subset, t) for t in TOLERANCES} for key, subset in cohorts().items()
    }


def reliability(values, subset):
    data = np.vstack([values[i] for i in subset])
    u = np.concatenate([np.repeat(group(i), len(values[i])) for i in subset])
    if not len(data):
        return {}
    y = data[:, 0]
    scores = dict(zip(SCORES, data[:, 1 : 1 + len(SCORES)].T, strict=True))
    result = calibration(y, u, scores)
    patients, ids, count = np.unique(u, return_counts=True, return_inverse=True)
    sample = np.random.default_rng(SEED).integers(len(patients), size=(DRAWS, len(patients)))
    by_patient = {}
    for name, p in scores.items():
        brier = np.bincount(ids, weights=(p - (y == 1)) ** 2) / count
        gap = np.bincount(ids, weights=p - (y == 1)) / count
        ece = np.zeros(len(count))
        for b in range(10):
            mask = np.minimum((p * 10).astype(int), 9) == b
            ece += np.abs(np.bincount(ids, weights=(p - (y == 1)) * mask)) / count
        by_patient[name] = np.column_stack((brier, gap, ece))
        prior = by_patient["previous"]
        result["scores"][name].update(
            mean_patient_ece=ece.mean(),
            patient_ece_delta95=np.quantile((ece - prior[:, 2])[sample].mean(1), [0.025, 0.975]),
            improved_ece=int((ece < prior[:, 2]).sum()),
            worse_brier=int((brier > prior[:, 0]).sum()),
            worst_brier=brier.max(),
            mean_abs_bias=np.abs(gap).mean(),
        )
    result["patient_columns"] = ["brier", "signed_bias", "ece"]
    result["patient_metrics"] = by_patient
    result["counts"] = count
    classes = {}
    for mode, probs in (("previous", data[:, -12:-6]), ("updated", data[:, -6:])):
        summary = {}
        for i, name in enumerate(LABELS):
            p = probs[:, i]
            target = y == i
            brier = np.bincount(ids, weights=(p - target) ** 2) / count
            bias = np.bincount(ids, weights=p - target) / count
            ece = np.zeros(len(count))
            for b in range(10):
                take = np.minimum((p * 10).astype(int), 9) == b
                ece += np.abs(np.bincount(ids, weights=(p - target) * take)) / count
            summary[name] = dict(
                brier=brier.mean(), bias=bias.mean(), ece=ece.mean(), support=int(target.sum())
            )
        classes[mode] = summary
    result["classes"] = classes
    return result


if __name__ == "__main__":
    archive = {}
    values = {}
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build, eligible() + controls()))
        for d, k, row, v in pool.map(record, items() + eligible() + controls(), chunksize=8):
            archive.setdefault(d, {})[k] = row
            values[d, k] = v
    groups = report(archive)
    metrics = {
        key: reliability(values, subset) for key, subset in cohorts().items() if key != "all_windows"
    }
    out = REPORT / "lsb-records.json"
    write(out, archive)
    sources = [
        out,
        REPORT / "lsb-frozen.json",
        FILE,
        SCREEN,
        Path("scripts/lsb_report.py"),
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
        REPORT / "lsb-summary.json",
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
