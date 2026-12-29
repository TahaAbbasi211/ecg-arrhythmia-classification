"""Paired automatic changes and probability reliability on identical residual grids."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.mve_cache import group, cache, items, tasks, held_hours, FOLLOW, HOURS, MANIFESTS
from scripts.mve_train import protocol
from scripts.mar_calibration import evaluate as calibration, SEED, DRAWS
from scripts.pbd_cache import EXCLUDE
from src.mve_consensus import evaluate
from scripts.tg_report import write
from scripts.pv_report import performance
from scripts.svc_report import after, summarize, TOLERANCES

from scripts.verify_assets import digest


from src.research import REPORT, save

MODES = ("locked", "full", "no_penalty", "tighter", "looser", "fixed_grid")


@lru_cache(None)
def settings():
    cfg = read("mve-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed inputs")
    return cfg, read("pbd-records")


def record(item):
    d, k = item
    cfg, baseline = settings()
    with np.load(cache(*item)) as f:
        row = dict(f)
    prior, keep, idx = row["prior"], row["keep"], row["idx"]
    policies, s = evaluate(row, group(item), cfg)
    y = row["y"][idx]
    old = row["prob"] >= 0
    values = np.column_stack([y, row["prob"], s["stacked"], s["mean"], s["score"]])
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        src = baseline[d][k][t]
        np.testing.assert_array_equal(before, after(np.asarray(src["before"]), np.asarray(src["full"])))
        result = dict(before=before, candidates=len(idx), original=int(old.sum()))
        if t == "36":
            expected = src["candidates"] - sum(src["full"]) - src.get("full_outside", 0)
            if old.sum() != expected or (old & (y == 1)).sum() != src["candidate_s"] - src["full"][1]:
                raise ValueError("Mismatch in prior candidate coverage")
            result.update(candidate_s=int((y == 1).sum()), original_s=int((old & (y == 1)).sum()))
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
        out[m] = stats
    if t == "36":
        out["candidate_s"] = sum(r["candidate_s"] for r in rows.values())
        out["original_s"] = sum(r["original_s"] for r in rows.values())
        out["original"] = sum(r["original"] for r in rows.values())
        for key in ("candidate_s", "original_s", "original"):
            out["with_" + key] = sum(int(r[key] > 0) for r in pooled.values())
        if not out["full"]["correct"] <= out["candidate_s"] <= out["before"]["s_as_v"]:
            raise ValueError("Inconsistent S recovery")
        out["beneficiaries"] = {
            name: int(row["full"][1]) for name, row in pooled.items() if row["full"][1]
        }
    return out


def cohorts():
    split = settings()[0]["protocol"]
    held = [item for item in items() if group(item) in split["held"]]
    return dict(
        all_windows=items(),
        historical=[i for i in tasks() if i in held],
        held=held,
        without_largest=[i for i in held if group(i) != EXCLUDE],
        svdb=[i for i in held if i[0] == "svdb"],
        ltstdb=[i for i in held if i[0].startswith("ltstdb")],
        target=[("svdb", "852")],
        reserved=held_hours(),
    )


def report(archive):
    if sorted((d, k) for d, rows in archive.items() for k in rows) != sorted(items()):
        raise ValueError("Incomplete evaluation")
    return {
        key: {t: summary(archive, subset, t) for t in TOLERANCES} for key, subset in cohorts().items()
    }


def reliability(values, subset):
    data = np.vstack([values[i] for i in subset])
    u = np.concatenate([np.repeat(group(i), len(values[i])) for i in subset])
    y, p, q, avg, score = data.T
    result = {}
    for key, mask in (("matched", p >= 0), ("expanded", p < 0)):
        if not mask.any():
            continue
        scores = dict(stacked=q[mask], mean=avg[mask], revised=score[mask])
        if key == "matched":
            metrics = calibration(y[mask], u[mask], dict(previous=p[mask], **scores))
        else:
            metrics = calibration(y[mask], u[mask], dict(previous=scores["mean"], **scores))
            del metrics["scores"]["previous"]
        result[key] = metrics
    return result


if __name__ == "__main__":
    archive = {}
    values = {}
    with ProcessPoolExecutor(4) as pool:
        for d, k, row, v in pool.map(record, items(), chunksize=8):
            archive.setdefault(d, {})[k] = row
            values[d, k] = v
    groups = report(archive)
    metrics = {
        key: reliability(values, subset) for key, subset in cohorts().items() if key != "all_windows"
    }
    out = REPORT / "mve-records.json"
    write(out, archive)
    sources = [
        out,
        REPORT / "mve-frozen.json",
        HOURS,
        *FOLLOW.values(),
        *MANIFESTS.values(),
        Path("scripts/mve_report.py"),
        Path("src/mve_consensus.py"),
        Path("scripts/mar_calibration.py"),
        Path("scripts/br_report.py"),
        Path("scripts/svc_report.py"),
    ]
    save(
        REPORT / "mve-summary.json",
        dict(
            groups=groups,
            reliability=metrics,
            seed=SEED,
            draws=DRAWS,
            sources={path.as_posix(): digest(path) for path in sources},
        ),
    )
    for key, v in groups.items():
        a = v["36"]
        print(key, a["before"]["s_as_v"], a["full"]["moves"], a["full"]["helped"], a["full"]["wrong"])
