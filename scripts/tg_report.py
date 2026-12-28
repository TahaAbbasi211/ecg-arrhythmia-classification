"""Evaluate the frozen graph decisions on retained beats and paired patient counts."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.pt_report import subject
from scripts.pv_cache import cache_file
from scripts.pv_report import performance
from scripts.svc_report import after, summarize, TOLERANCES
from scripts.tg_cache import cache, split
from scripts.tg_freeze import protocol
from scripts.tg_ltstdb import FILE, DB, PREVIOUS, MORE
from scripts.verify_assets import digest
from src.graph_scores import masks, scores, revise
from src.graph_guard import guarded
from src.research import REPORT, save

MODES = ("graph", "temporal", "node", "initial", "full")


@lru_cache(None)
def settings():
    cfg = read("tg-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed graph inputs")
    return cfg, read("pt-records")


def record(item):
    d, k = item
    cfg, previous = settings()
    with np.load(cache(d, k)) as a, np.load(cache_file(d, k)) as f:
        p, prior, keep, idx, x = (a[n] for n in ("p", "prior", "keep", "idx", "x"))
        row = {n: f[n] for n in ("p", "base", "times", "labels", "y")}
    np.testing.assert_array_equal(p, row["p"])
    values = scores(x, cfg["models"])
    args = prior, keep, idx, x, values, cfg["limits"]
    policies = {m: revise(*args, m) for m in ("graph", "temporal", "node")}
    policies.update(initial=revise(*args), full=guarded(*args))
    eligible, _ = masks(x)
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        if d != DB:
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


def unit(d, k, links):
    return "ltstdb-" + links[d][k] if d == DB else subject(d, k, links)


def groups(records, links):
    parts = {**split(), DB: [(DB, k) for k in records]}
    used = set()
    for items in parts.values():
        current = {unit(*r, links) for r in items}
        if current & used:
            raise ValueError("Patient overlap")
        used.update(current)
    archive = sum(split().values(), [])
    hold = parts["test"] + parts["long"] + parts["nsr"]
    return dict(
        **parts,
        svdb=[r for r in archive if r[0] == "svdb"],
        svdb_test=[r for r in hold if r[0] == "svdb"],
        held=hold,
        archive=archive,
        all_windows=archive + parts[DB],
    )


def summary(archive, items, t, links):
    rows = {(d, k): archive[d][k][t] for d, k in items}
    pooled = {}
    for (d, k), r in rows.items():
        dest = pooled.setdefault(unit(d, k, links), {})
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


def write(out, archive):
    out.write_text(
        json.dumps(archive, default=lambda v: v.tolist(), allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )


if __name__ == "__main__":
    provenance = [REPORT / "tg-frozen.json", Path("src/graph_guard.py"), Path("scripts/tg_report.py")]
    archive = generate(sum(split().values(), []) + [(DB, k) for k in json.loads(FILE.read_text())])
    result = report(archive)
    out = REPORT / "tg-records.json"
    write(out, archive)
    inputs = [
        out,
        *provenance,
        FILE,
        PREVIOUS,
        MORE,
        Path("scripts/tg_external.py"),
        Path("scripts/tg_ltstdb.py"),
    ]
    save(
        REPORT / "tg-summary.json",
        dict(groups=result, sources={p.as_posix(): digest(p) for p in inputs}),
    )
    for g, v in result.items():
        a = v["36"]
        print(g, a["before"]["s_as_v"], a["full"]["moves"], a["full"]["helped"], a["full"]["wrong"])
