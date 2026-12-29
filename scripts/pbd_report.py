"""Paired patient and window evaluation against prior temporal voting decisions."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.dig_cache import MANIFESTS
from scripts.cpr_cache import extra_tasks
from scripts.mar_report import later_tasks
from scripts.pbd_cache import cache, group, tasks, fresh, EXCLUDE, held_hours
from scripts.pbd_train import protocol
from scripts.pbd_extra import FILE as HOURS
from scripts.piv_extra import FILE as EXTRA
from scripts.mar_more import FILE as LATER
from scripts.tg_report import groups, write
from scripts.pv_report import performance
from scripts.svc_report import after, summarize, TOLERANCES
from scripts.tg_ltstdb import FILE, DB
from scripts.verify_assets import digest
from src.pbd import MODES as HEADS, apply, infer
from src.pbd_guard import guarded
from src.research import REPORT, save

MODES = (*HEADS, "locked", "guard_balanced", "guard_beat")
PROBS = ("previous", *HEADS)


@lru_cache(None)
def settings():
    cfg = read("pbd-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed inputs")
    return cfg, read("piv-records")


def original(item):
    return item[0].removeprefix("refit-"), item[1]


def record(item):
    d, k = item
    cfg, baseline = settings()
    source = original(item)
    name = group(source)
    with np.load(cache(*source, source != item)) as file:
        a = dict(file)
    row = a
    prior, keep, idx = a["prior"], a["keep"], a["idx"]
    policies = {}
    values = [a["prob"]]
    for mode in HEADS:
        model = cfg["models"][mode]
        q, r, h = infer(a, name, model)
        values.append(q)
        locked, _ = apply(a, q, r, model["limit"])
        revised, _ = guarded(a, q, r, h, model["limit"])
        policies["locked" if mode == "full" else mode] = locked
        policies["full" if mode == "full" else "guard_" + mode] = revised
    probs = np.stack(values)
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        if d != "reserved" and source == item:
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


def summary(archive, items, t):
    rows = {(d, k): archive[d][k][t] for d, k in items}
    pooled = {}
    for (d, k), r in rows.items():
        dest = pooled.setdefault(group(original((d, k))), {})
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
    config = settings()[0]["protocol"]
    held = set(config["held"])
    parts["independent"] = [r for r in parts["historical"] + later_tasks() if group(r) in held]
    parts["independent_all"] = [r for r in parts["all_windows"] if group(r) in held]
    parts["independent_no_s3077"] = [r for r in parts["independent_all"] if group(r) != EXCLUDE]
    parts["target"] = [("svdb", "852")]
    parts["ltstdb_without_largest"] = [r for r in parts["ltstdb_all"] if group(r) != EXCLUDE]
    parts["refit"] = sensitivity()
    parts["reserved"] = held_hours()
    if any(group(x) not in held for x in held_hours()):
        raise ValueError("Unseen hours outside the held group")
    parts["all_windows"] += held_hours()
    if sorted((d, k) for d, rows in archive.items() for k in rows) != sorted(
        parts["all_windows"] + parts["refit"]
    ):
        raise ValueError("Incomplete paired evaluation")
    output = {name: {t: summary(archive, items, t) for t in TOLERANCES} for name, items in parts.items()}

    for key in ("independent", "independent_all", "independent_no_s3077"):
        for t in TOLERANCES:
            output[key][t]["recovered_since_mar"] = concentration(archive, parts[key], t)
    return output


def sensitivity():
    return [
        ("refit-" + d, k)
        for d, k in tasks()
        if group((d, k)).startswith("ltstdb-") and group((d, k)) != EXCLUDE
    ]


def concentration(archive, items, t):
    previous = settings()[1]
    result = {}
    for d, k in items:
        name = group((d, k))
        counts = result.setdefault(name, [0, 0])
        counts[0] += int(previous[d][k][t]["full"][1])
        counts[1] += int(archive[d][k][t]["full"][1])
    counts = {name: v for name, v in sorted(result.items()) if sum(v)}
    return dict(
        by_patient=counts,
        prior=sum(v[0] for v in counts.values()),
        combined=sum(map(sum, counts.values())),
    )


def generate(tasks):
    archive = {}
    with ProcessPoolExecutor(4) as pool:
        for d, k, row in pool.map(record, tasks, chunksize=8):
            archive.setdefault(d, {})[k] = row
    return archive


if __name__ == "__main__":
    archive = generate(tasks() + fresh() + held_hours() + sensitivity())
    result = report(archive)
    out = REPORT / "pbd-records.json"
    write(out, archive)
    sources = [
        out,
        REPORT / "pbd-frozen.json",
        EXTRA,
        LATER,
        HOURS,
        Path("scripts/pbd_report.py"),
        Path("src/pbd_guard.py"),
        Path("scripts/pbd_extra.py"),
        Path("scripts/br_report.py"),
        Path("scripts/svc_report.py"),
        *MANIFESTS.values(),
    ]
    save(
        REPORT / "pbd-summary.json",
        dict(groups=result, sources={p.as_posix(): digest(p) for p in sources}),
    )
    for g, v in result.items():
        a = v["36"]
        print(g, a["before"]["s_as_v"], a["full"]["moves"], a["full"]["helped"], a["full"]["wrong"])
