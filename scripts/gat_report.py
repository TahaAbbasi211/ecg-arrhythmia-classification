"""Evaluate percentile GAT gates on retained beats and paired patient counts."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.gat_train import inputs
from scripts.gat_replication import FILE as NEXT, DB as FOLLOW
from scripts.tg_report import groups, unit, write
from scripts.pv_cache import cache_file
from scripts.pv_report import performance
from scripts.svc_report import after, summarize, TOLERANCES
from scripts.tg_cache import split
from scripts.gat_freeze import protocol
from scripts.tg_ltstdb import FILE, DB
from scripts.verify_assets import digest
from src.gat_gate import ensembles
from src.gat_guard import guarded
from src.research import REPORT, save

MODES = ("fixed", "mean", "uniform", "initial", "full")


@lru_cache(None)
def settings():
    cfg = read("gat-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed graph inputs")
    return cfg, read("tg-records")


def record(item, experiment=None):
    d, k = item
    cfg, previous = settings()
    if experiment is not None:
        cfg = dict(cfg, models=experiment)
    prior, keep, idx, x, _ = inputs(d, k)
    values = ensembles(x, cfg["models"])
    args = prior, keep, idx, x
    policies = {m: guarded(*args, values, cfg["limit"], m)[0] for m in ("initial", "mean", "fixed")}
    policies["full"], _, eligible = guarded(*args, values, cfg["limit"])
    policies["uniform"] = guarded(*args, ensembles(x, cfg["models"], True), cfg["limit"])[0]
    with np.load(cache_file(d, k)) as f:
        row = {n: f[n] for n in ("p", "base", "times", "labels", "y")}
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        if d != FOLLOW:
            src = previous[d][k][t]
            np.testing.assert_array_equal(
                before, after(np.asarray(src["before"]), np.asarray(src["full"]))
            )
        result = dict(before=before, candidates=len(idx))
        if t == "36":
            # Count opportunities after prediction. These labels never enter the graph.
            target = row["y"][idx] == 1
            result.update(
                candidate_s=int(target.sum()),
                eligible_s=int((target & eligible).sum()),
                eligible=int(eligible.sum()),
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
            outside = int(changed.sum() - delta.sum())
            if outside:
                result[mode + "_outside"] = outside
        out[t] = result
    return d, k, out


def summary(archive, items, t, links):
    rows = {(d, k): archive[d][k][t] for d, k in items}
    pooled = {}
    for (d, k), r in rows.items():
        dest = pooled.setdefault(unit(DB if d == FOLLOW else d, k, links), {})
        for name, value in r.items():
            dest[name] = dest.get(name, 0) + np.asarray(value, dtype=np.int64)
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
        for field in ("candidate_s", "eligible_s", "eligible"):
            out[field] = sum(int(row[field]) for row in rows.values())
        if not (
            out["full"]["correct"] <= out["eligible_s"] <= out["candidate_s"] <= out["before"]["s_as_v"]
        ):
            raise ValueError("Inconsistent S recovery counts")
    return out


def report(archive):
    records = json.loads(FILE.read_text())
    links = read("svc-summary")["links"]
    links[DB] = {k: r["patient"] for k, r in records.items()}
    parts = groups(records, links)
    follow = json.loads(NEXT.read_text())
    if follow.keys() != records.keys() or any(
        r["patient"] != links[DB][k] or r["start"] == records[k]["start"] for k, r in follow.items()
    ):
        raise ValueError("Invalid replication cohort")
    parts[FOLLOW] = [(FOLLOW, k) for k in follow]
    parts["ltstdb_both"] = parts[DB] + parts[FOLLOW]
    parts["all_windows"] += parts[FOLLOW]
    if sorted((d, k) for d, rows in archive.items() for k in rows) != sorted(parts["all_windows"]):
        raise ValueError("Incomplete graph evaluation")
    return {
        name: {t: summary(archive, items, t, links) for t in TOLERANCES} for name, items in parts.items()
    }


def generate(tasks):
    archive = {}
    with ProcessPoolExecutor(4) as pool:
        for d, k, row in pool.map(record, tasks, chunksize=8):
            archive.setdefault(d, {})[k] = row
    return archive


if __name__ == "__main__":
    tasks = sum(split().values(), []) + [
        (d, k) for d, path in [(DB, FILE), (FOLLOW, NEXT)] for k in json.loads(path.read_text())
    ]
    archive = generate(tasks)
    result = report(archive)
    out = REPORT / "gat-records.json"
    write(out, archive)
    sources = [
        out,
        REPORT / "gat-frozen.json",
        FILE,
        NEXT,
        Path("scripts/gat_replication.py"),
        Path("scripts/gat_report.py"),
        Path("src/gat_guard.py"),
        Path("scripts/tg_ltstdb.py"),
        Path("scripts/tg_report.py"),
        Path("scripts/svc_report.py"),
        Path("scripts/br_report.py"),
    ]
    save(
        REPORT / "gat-summary.json",
        dict(groups=result, sources={p.as_posix(): digest(p) for p in sources}),
    )
    for g, v in result.items():
        a = v["36"]
        print(g, a["before"]["s_as_v"], a["full"]["moves"], a["full"]["helped"], a["full"]["wrong"])
