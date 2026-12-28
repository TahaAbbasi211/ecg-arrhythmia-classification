"""Paired patient and window evaluation against locked multiscale ECG decisions."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.dig_cache import parts, MANIFESTS
from scripts.cpr_cache import cache, extra_tasks, patient, links as identities
from scripts.cpr_freeze import protocol
from scripts.tg_report import groups, write
from scripts.pv_report import performance
from scripts.svc_report import after, summarize, TOLERANCES
from scripts.tg_ltstdb import FILE, DB
from scripts.verify_assets import digest
from src.cpr import MODES as HEADS, evidence, classify
from src.cpr_guard import guarded
from src.encoder_rank import revise
from src.research import REPORT, save

MODES = (*HEADS, "initial", "repeated", "ordinary", "threshold")
PROBS = ("incoming", *HEADS)


@lru_cache(None)
def settings():
    cfg = read("cpr-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed retrieval inputs")
    return cfg, read("mst-records"), identities()


def record(item):
    d, k = item
    cfg, baseline, links = settings()
    person = patient(d, k, links)
    domain = person.split("-")[0]
    with np.load(cache(d, k)) as a:
        row = {key: a[key] for key in ("p", "base", "times", "labels", "y")}
        prior, keep, idx, x, p = [a[key] for key in ("prior", "keep", "idx", "x", "prob")]
    h = evidence(x, p, np.repeat(person, len(idx)), cfg["bank"])
    policies = {}
    values = [p]
    for mode in HEADS:
        initial, q, _ = classify(prior, keep, idx, x, h, domain, cfg, mode)
        policies[mode], route = guarded(prior, keep, idx, x, h, q)
        values.append(q)
        if mode == "full":
            policies["initial"] = initial
            policies["repeated"] = revise(prior, keep, idx, route == 1)
            policies["ordinary"] = revise(prior, keep, idx, route >= 2)
            policies["threshold"] = revise(prior, keep, idx, q > 0.80)
    probs = np.stack(values)
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        src = baseline[d][k][t]
        np.testing.assert_array_equal(before, after(np.asarray(src["before"]), np.asarray(src["full"])))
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
    parts["independent"] = parts["held"] + parts["ltstdb_all"]
    parts["historical"] = parts["all_windows"].copy()
    parts["additional"] = extra_tasks()
    parts["all_windows"] += parts["additional"]
    parts["replication"] = parts["ltstdb_all"] + parts["nsr"] + parts["additional"]
    known = {patient(d, k, links) for d, k in parts["independent"]}
    if any(patient(d, k, links) not in known for d, k in parts["additional"]):
        raise ValueError("Unexpected patient pool")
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
    tasks = sum(parts().values(), []) + extra_tasks()
    archive = generate(tasks)
    result = report(archive)
    out = REPORT / "cpr-records.json"
    write(out, archive)
    sources = [
        out,
        REPORT / "cpr-frozen.json",
        Path("scripts/cpr_report.py"),
        Path("src/cpr_guard.py"),
        Path("scripts/svc_report.py"),
        Path("scripts/br_report.py"),
        *MANIFESTS.values(),
        Path("configs/mst-additional.json"),
    ]
    save(
        REPORT / "cpr-summary.json",
        dict(groups=result, sources={p.as_posix(): digest(p) for p in sources}),
    )
    for g, v in result.items():
        a = v["36"]
        print(g, a["before"]["s_as_v"], a["full"]["moves"], a["full"]["helped"], a["full"]["wrong"])
