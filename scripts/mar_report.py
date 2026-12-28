"""Paired patient and window evaluation against locked cross-patient ECG decisions."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.dig_cache import parts, MANIFESTS
from scripts.cpr_cache import extra_tasks
from scripts.mar_freeze import protocol, inputs, unit as patient
from scripts.mar_more import records as more, FILE as LATER
from scipy.special import expit
from scripts.tg_report import groups, write
from scripts.pv_report import performance
from scripts.svc_report import after, summarize, TOLERANCES
from scripts.tg_ltstdb import FILE, DB
from scripts.verify_assets import digest
from src.mar import design, decide, MODES as HEADS
from src.mar_guard import guarded
from src.encoder_rank import revise
from src.research import REPORT, save

MODES = (*HEADS, "locked", "restricted", "local", "threshold", "uncontrolled")
PROBS = ("previous", "transformer", "retrieval", *HEADS)


def later_tasks():
    return [("later-" + d, k) for d, k in more()]


@lru_cache(None)
def settings():
    cfg = read("mar-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed risk protocol")
    return cfg, read("cpr-records")


def record(item):
    d, k = item
    cfg, baseline = settings()
    person, row, keep, prior, idx, x, p, old, retr, h, m = inputs(d, k)
    policies = {}
    values = [old, p, retr]
    for mode in HEADS:
        model = cfg["models"][mode]
        q = expit(design(p, retr, m, mode) @ model["weights"])
        values.append(q)
        updated, route = guarded(prior, keep, idx, x, h, m, p, q, model["limit"])
        policies[mode] = updated
        if mode == "full":
            policies["locked"] = decide(prior, keep, idx, x, h, m, q, model["limit"])[0]
            policies["uncontrolled"] = decide(prior, keep, idx, x, h, m, q, 0)[0]
            policies["restricted"] = revise(prior, keep, idx, (route > 0) & (route < 3))
            policies["local"] = revise(prior, keep, idx, route == 3)
            policies["threshold"] = revise(prior, keep, idx, q > model["limit"])
    probs = np.stack(values)
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        if not d.startswith("later-"):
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
            mean = np.mean(loss, 0)
            out["patient_mean"] = {
                key: dict(nll=mean[i], brier=mean[i + len(PROBS)]) for i, key in enumerate(PROBS)
            }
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
    parts["historical"] = parts["all_windows"] + extra_tasks()
    parts["later"] = [item for item in later_tasks() if item[0] != "later-mitdb"]
    parts["paced"] = [item for item in later_tasks() if item[0] == "later-mitdb"]
    parts["all_windows"] = parts["historical"] + later_tasks()
    risk = set(read("mar-frozen")["protocol"]["risk"])
    held = parts["held"] + parts["ltstdb_all"] + extra_tasks()

    def safe(item):
        return patient(*item, links) not in risk

    parts["risk"] = [item for item in held if not safe(item)]
    parts["independent"] = [item for item in held if safe(item)]
    parts["later_held"] = [item for item in parts["later"] if safe(item)]
    excluded = {
        patient(*item, links) for g in ("fit", "calibrate", "target", "risk") for item in parts[g]
    }
    evaluation = parts["independent"] + parts["later_held"] + parts["paced"]
    if any(patient(*item, links) in excluded for item in evaluation):
        raise ValueError("Overlapping groups")
    if set(patient(*item, links) for item in parts["risk"]) != risk:
        raise ValueError("Risk cohort changed")
    if sorted((d, k) for d, rows in archive.items() for k in rows) != sorted(parts["all_windows"]):
        raise ValueError("Incomplete retrieval evaluation")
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
    tasks = sum(parts().values(), []) + extra_tasks() + later_tasks()
    archive = generate(tasks)
    result = report(archive)
    out = REPORT / "mar-records.json"
    write(out, archive)
    sources = [
        out,
        REPORT / "mar-frozen.json",
        LATER,
        Path("scripts/mar_report.py"),
        Path("src/mar_guard.py"),
        Path("scripts/svc_report.py"),
        Path("scripts/br_report.py"),
        *MANIFESTS.values(),
        Path("configs/mst-additional.json"),
    ]
    save(
        REPORT / "mar-summary.json",
        dict(groups=result, sources={p.as_posix(): digest(p) for p in sources}),
    )
    for g, v in result.items():
        a = v["36"]
        print(g, a["before"]["s_as_v"], a["full"]["moves"], a["full"]["helped"], a["full"]["wrong"])
