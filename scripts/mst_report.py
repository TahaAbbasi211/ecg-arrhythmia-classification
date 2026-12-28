"""Evaluate multiscale transformer decisions on retained beats and paired patient counts."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.dig_cache import parts, MANIFESTS
from scripts.encoder_cache import cache as previous
from scripts.mst_cache import cache
from scripts.mst_additional import cache as extra, records as additional, FILE as SAMPLE
from scripts.mst_freeze import protocol
from scripts.tg_report import groups, unit, write
from scripts.pv_cache import cache_file
from scripts.pv_report import performance
from scripts.svc_report import after, summarize, TOLERANCES
from scripts.tg_ltstdb import FILE, DB
from scripts.verify_assets import digest
from src.mst_guard import guarded
from src.mst_policy import decide
from src.encoder_rank import revise
from src.research import REPORT, save

MODES = ("full", "plain", "single", "initial", "raw", "high", "distinct", "rhythm", "supported")


@lru_cache(None)
def settings():
    import torch
    from src.mst_model import restore

    torch.set_num_threads(1)
    cfg = read("mst-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed inputs")
    models = cfg["models"]
    nets = {k: [restore(m) for m in r["family"]] for k, r in models.items()}
    return models, nets, read("encoder-records")


def patient(d, k, links):
    d = d.removeprefix("extra-")
    if d == "ltdb":
        d = "ltdb_repeat"
    return unit(DB if d in MANIFESTS else d, k, links)


def extra_tasks():
    return [("extra-" + d, k) for d, k in additional()]


def inputs(d, k):
    keys = ("p", "base", "times", "labels", "y")
    if d.startswith("extra-"):
        with np.load(extra(d[6:], k)) as a:
            return {n: a[n] for n in keys}, a["prior"], a["keep"], a["idx"], a["x"], a["w"]
    with np.load(previous(d, k)) as a, np.load(cache(d, k)) as c, np.load(cache_file(d, k)) as f:
        np.testing.assert_array_equal(a["p"], f["p"])
        np.testing.assert_array_equal(c["centers"], a["p"][a["idx"]])
        return {n: f[n] for n in keys}, a["prior"], a["keep"], a["idx"], a["x"], c["w"]


def record(item):
    from src.mst_model import predict

    d, k = item
    cfg, nets, baseline = settings()
    row, prior, keep, idx, x, w = inputs(d, k)
    policies = {}
    for mode, model in cfg.items():
        z = predict(w, x, nets[mode], model["center"], model["scale"])
        args = prior, keep, idx, x, z, model["calibration"]
        calls, p, _, r = guarded(*args)
        policies[mode] = calls
        if mode == "full":
            policies["initial"] = decide(*args)[0]
            policies["raw"], raw, _, _ = guarded(*args, raw=True)
            probs = np.stack((raw, p))
            policies["high"] = revise(prior, keep, idx, p > model["calibration"]["limit"])
            for i, key in enumerate(("distinct", "rhythm", "supported"), 1):
                policies[key] = revise(prior, keep, idx, r == i)
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        if not d.startswith("extra-"):
            src = baseline[d][k][t]
            np.testing.assert_array_equal(
                before, after(np.asarray(src["before"]), np.asarray(src["full"]))
            )
        result = dict(before=before, candidates=len(idx))
        if t == "36":
            target = row["y"][idx] == 1
            q = np.where(target, probs, 1 - probs)
            result.update(
                candidate_s=int(target.sum()),
                loss=np.concatenate(
                    (-np.log(np.maximum(q, 1e-15)).sum(1), ((probs - target) ** 2).sum(1))
                ),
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
        dest = pooled.setdefault(patient(d, k, links), {})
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
        loss = [r["loss"] / r["candidates"] for r in pooled.values() if r["candidates"]]
        if loss:
            out["patient_mean"] = dict(
                zip(("raw_nll", "nll", "raw_brier", "brier"), np.mean(loss, 0), strict=True)
            )
        if not out["full"]["correct"] <= out["candidate_s"] <= out["before"]["s_as_v"]:
            raise ValueError("Inconsistent S recovery counts")
    return out


def report(archive):
    records = json.loads(FILE.read_text())
    links = read("svc-summary")["links"]
    links[DB] = {k: r["patient"] for k, r in records.items()}
    parts = groups(records, links)
    parts["ltstdb_all"] = parts[DB].copy()
    for d, path in MANIFESTS.items():
        if d == DB:
            continue
        follow = json.loads(path.read_text())
        if follow.keys() != records.keys() or any(
            r["patient"] != links[DB][k] or r["start"] == records[k]["start"] for k, r in follow.items()
        ):
            raise ValueError("Invalid replication cohort")
        parts[d] = [(d, k) for k in follow]
        parts["ltstdb_all"] += parts[d]
        parts["all_windows"] += parts[d]
    parts["independent"] = parts["held"] + parts["ltstdb_all"]
    parts["historical"] = parts["all_windows"].copy()
    parts["additional"] = extra_tasks()
    parts["all_windows"] += parts["additional"]
    parts["unseen_windows"] = parts["ltstdb_all"] + parts["nsr"] + parts["additional"]
    known = {patient(d, k, links) for d, k in parts["independent"]}
    if any(patient(d, k, links) not in known for d, k in parts["additional"]):
        raise ValueError("Unexpected patient pool")
    if sorted((d, k) for d, rows in archive.items() for k in rows) != sorted(parts["all_windows"]):
        raise ValueError("Incomplete transformer evaluation")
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
    tasks = sum(parts().values(), []) + extra_tasks()
    archive = generate(tasks)
    result = report(archive)
    out = REPORT / "mst-records.json"
    write(out, archive)
    sources = [
        out,
        REPORT / "mst-frozen.json",
        *MANIFESTS.values(),
        Path("scripts/dig_replication.py"),
        Path("scripts/mst_report.py"),
        SAMPLE,
        Path("scripts/mst_additional.py"),
        Path("scripts/mst_signal.py"),
        Path("src/mst_guard.py"),
        Path("src/domain_guard.py"),
        Path("scripts/tg_ltstdb.py"),
        Path("scripts/tg_report.py"),
        Path("scripts/svc_report.py"),
        Path("scripts/br_report.py"),
    ]
    save(
        REPORT / "mst-summary.json",
        dict(groups=result, sources={p.as_posix(): digest(p) for p in sources}),
    )
    for g, v in result.items():
        a = v["36"]
        print(g, a["before"]["s_as_v"], a["full"]["moves"], a["full"]["helped"], a["full"]["wrong"])
