"""Audit residual timing against the guarded S/V baseline with paired matching."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.pt_cache import cache, groups
from scripts.pt_external import hours
from scripts.pt_nsr import FILE, keys as nsr_keys
from scripts.pv_cache import cache_file
from scripts.pv_report import performance
from scripts.svc_report import after, summarize, TOLERANCES
from scripts.verify_assets import digest
from src.pt_timing import revise
from src.research import REPORT, save

MODES = ("initial", "pause_guard", "full", "normal_only", "without_p", "without_t")


@lru_cache(None)
def previous():
    return read("svc-records")


def record(item):
    d, k = item
    with np.load(cache(d, k)) as a, np.load(cache_file(d, k)) as f:
        p, prior, keep, idx, x, raw = (a[n] for n in ("p", "prior", "keep", "idx", "x", "raw"))
        row = {n: f[n] for n in ("p", "base", "times", "labels", "y")}
    np.testing.assert_array_equal(p, row["p"])
    policies = {m: revise(prior, keep, idx, raw if m == "without_t" else x, m) for m in MODES}
    out = {}
    for t in TOLERANCES:
        scores = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(scores["before"], scores["parent"])
        if d in previous():
            old = previous()[d][k][t]
            np.testing.assert_array_equal(
                before, after(np.asarray(old["before"]), np.asarray(old["guarded"]))
            )
        result = dict(before=before, candidates=len(idx))
        for mode, calls in policies.items():
            delta = scores[mode] - scores["parent"]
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


def subject(d, k, links):
    if d.startswith("nsrdb_"):
        return "nsrdb-" + k
    if d.startswith("ltdb_"):
        return "ltdb-" + k
    if d in ("svdb", "edb", "incartdb", "mitdb"):
        return d + "-" + links.get(d, {}).get(k, k)
    return "af-" + k


def cohorts(links):
    original = groups()
    all_old = original["develop"] + original["replay"]
    extra = hours()
    sample = json.loads(FILE.read_text())
    if sorted(sample) != nsr_keys():
        raise ValueError("Invalid NSRDB cohort")
    new = [("nsrdb_" + str(v["hour"]), k) for k, v in sample.items()]
    if len(set(all_old)) != len(all_old) or {subject(*r, links) for r in all_old} & {
        subject(*r, links) for r in extra + new
    }:
        raise ValueError("Overlapping validation subjects")
    return dict(
        **original,
        archived=all_old,
        target=[("svdb", "852")],
        svdb=[r for r in all_old if r[0] == "svdb"],
        svdb_replay=[r for r in original["replay"] if r[0] == "svdb"],
        ltdb=[r for r in extra if r[0].startswith("ltdb_")],
        long_af=[r for r in extra if r[0].startswith("ltafdb_")],
        external=extra,
        nsrdb=new,
        all_windows=all_old + extra + new,
    )


def summary(archive, items, t, links):
    rows = {(d, k): archive[d][k][t] for d, k in items}
    pooled = {}
    for (d, k), r in rows.items():
        dest = pooled.setdefault(subject(d, k, links), {})
        for name, value in r.items():
            dest[name] = dest.get(name, 0) + np.asarray(value, dtype=np.int64)
    a = np.stack([r["before"] for r in rows.values()])
    out = dict(
        windows=len(rows),
        subjects=len(pooled),
        candidates=sum(r["candidates"] for r in rows.values()),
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
    return out


def report(archive):
    links = read("svc-summary")["links"]
    return {
        name: {t: summary(archive, items, t, links) for t in TOLERANCES}
        for name, items in cohorts(links).items()
    }


if __name__ == "__main__":
    links = read("svc-summary")["links"]
    tasks = cohorts(links)["all_windows"]
    archive = {}
    with ProcessPoolExecutor(4) as pool:
        for d, k, row in pool.map(record, tasks, chunksize=8):
            archive.setdefault(d, {})[k] = row
    result = report(archive)
    out = REPORT / "pt-records.json"
    out.write_text(
        json.dumps(archive, default=lambda v: v.tolist(), allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    inputs = [
        out,
        REPORT / "svc-summary.json",
        REPORT / "svc-records.json",
        Path("src/pt_timing.py"),
        Path("scripts/pt_cache.py"),
        Path("scripts/pt_external.py"),
        Path("scripts/pt_nsr.py"),
        FILE,
        Path("scripts/pt_report.py"),
        *[Path("configs") / (d + ".json") for d in ("ltdb", "ltafdb", "ltafdb-6h")],
    ]
    save(
        REPORT / "pt-summary.json",
        dict(groups=result, sources={p.as_posix(): digest(p) for p in inputs}),
    )
    for g, v in result.items():
        a = v["36"]
        print(g, a["before"]["s_as_v"], a["full"]["moves"], a["full"]["helped"], a["full"]["wrong"])
