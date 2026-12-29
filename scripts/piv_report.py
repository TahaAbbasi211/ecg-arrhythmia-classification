"""Paired patient and window evaluation against locked morphology ECG decisions."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.dig_cache import MANIFESTS
from scripts.cpr_cache import extra_tasks, links as identities
from scripts.mar_report import later_tasks
from scripts.piv_cache import cache, person, tasks, fresh
from scripts.piv_train import infer, domain, protocol
from scripts.piv_extra import FILE as EXTRA
from scripts.mar_more import FILE as LATER
from scripts.tg_report import groups, write
from scripts.pv_report import performance
from scripts.svc_report import after, summarize, TOLERANCES
from scripts.tg_ltstdb import FILE, DB
from scripts.verify_assets import digest
from src.piv import MODES as HEADS, apply
from src.piv_guard import guarded, protected
from src.encoder_rank import revise
from src.research import REPORT, save

MODES = (*HEADS, "locked", "sustained", "regular", "before_cutoff", "before_veto")
PROBS = ("previous", *HEADS)


@lru_cache(None)
def settings():
    cfg = read("piv-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed inputs")
    return cfg, read("mar-records"), identities(), read("piv-guard")


def record(item):
    d, k = item
    cfg, baseline, mapping, thresholds = settings()
    name = person(item, mapping)
    with np.load(cache(*item)) as file:
        a = {key: file[key] for key in file.files}
    row = a
    prior, keep, idx = a["prior"], a["keep"], a["idx"]
    policies = {}
    values = [a["prob"]]
    for mode in HEADS:
        q, r, limit, h, v = infer(a, name, cfg, mode)
        values.append(q)
        locked, _ = apply(prior, keep, idx, q, r, limit)
        if mode == "full":
            policies["locked"] = locked
            policies["before_cutoff"] = revise(prior, keep, idx, r > 0)
            threshold = thresholds.get(domain(name, cfg), {}).get("limit", 1.0)
            policies["before_veto"], route = guarded(a, q, r, threshold, h, v)
            policies[mode], route = protected(a, q, route, limit)
            policies["sustained"] = revise(prior, keep, idx, route == 3)
            policies["regular"] = revise(prior, keep, idx, (route > 0) & (route < 3))
        else:
            policies[mode] = locked
    probs = np.stack(values)
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        if not d.startswith("fresh-"):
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
        dest = pooled.setdefault(person((d, k), links), {})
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
    parts["all_windows"] += fresh()
    parts["fresh"] = fresh()
    config = read("piv-frozen")["protocol"]
    trained = set(config["fit"] + config["score"] + ["svdb-852"])
    for key in ("svdb", "edb"):
        trained.update(config["plans"][key]["risk"])

    def held(items):
        return [r for r in items if person(r, links) not in trained]

    parts["independent"] = held(parts["historical"] + later_tasks())
    parts["fresh_held"] = held(parts["fresh"])
    parts["ltstdb_without_largest"] = [
        r for r in parts["ltstdb_all"] if person(r, links) != "ltstdb-s3077"
    ]
    parts["eligible_domains"] = [
        r for r in parts["independent"] if person(r, links).split("-")[0] in ("svdb", "edb", "ltstdb")
    ]
    for item in parts["ltstdb_all"]:
        name = person(item, links)
        folds = [plan for plan in config["plans"].values() if name in plan.get("test", [])]
        if len(folds) != 1 or name in folds[0]["score"] + folds[0]["risk"]:
            raise ValueError("Overlapping LTSTDB group")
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
    archive = generate(tasks() + fresh())
    result = report(archive)
    out = REPORT / "piv-records.json"
    write(out, archive)
    sources = [
        out,
        REPORT / "piv-frozen.json",
        REPORT / "piv-guard.json",
        EXTRA,
        LATER,
        Path("scripts/piv_report.py"),
        Path("src/piv_guard.py"),
        Path("scripts/piv_guard.py"),
        Path("scripts/piv_extra.py"),
        Path("scripts/br_report.py"),
        Path("scripts/svc_report.py"),
        *MANIFESTS.values(),
    ]
    save(
        REPORT / "piv-summary.json",
        dict(groups=result, sources={p.as_posix(): digest(p) for p in sources}),
    )
    for g, v in result.items():
        a = v["36"]
        print(g, a["before"]["s_as_v"], a["full"]["moves"], a["full"]["helped"], a["full"]["wrong"])
