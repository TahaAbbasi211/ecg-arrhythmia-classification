"""Account for ventricular recovery and S losses on fixed, complete timelines."""

import csv
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.acp_cache import cache
from scripts.acp_report import summarize, table
from scripts.dro_report import read
from scripts.lpr_audit import labels
from scripts.pv_base import events
from scripts.rsn_metrics import reference
from scripts.verify_assets import digest
from scripts.vq_cache import build, development, features
from scripts.vq_data import FILE, selection, history, rank, download
from scripts.vq_development import TARGET
from scripts.vq_train import sources as training
from src.research import save, REPORT
from src.vq import policy, ROUTES, FIELDS


def sources():
    paths = [
        FILE,
        REPORT / "vq-frozen.json",
        *[
            Path(f"scripts/{k}.py")
            for k in (
                "vq_report",
                "rsn_metrics",
                "lpr_audit",
                "pv_base",
                "acp_report",
                "msv_report",
                "psr_intervals",
            )
        ],
    ]
    return {p.as_posix(): digest(p) for p in paths}


def verify(data):
    prior = history()
    records = data["records"]
    if set(prior) & set(data["counts"]) or set(records) & set(prior):
        raise ValueError("Reused patient")
    if (
        rank(data["counts"]) != data["arms"]
        or set(records) != set(data["arms"])
        or set(records) != set(data["yield"])
    ):
        raise ValueError("Incomplete screen")
    seen = {r["dat"] for r in prior.values()}
    if len({r["dat"] for r in records.values()} - seen) != len(records):
        raise ValueError("Repeated waveform")


def evaluate(item):
    k, old, hashes = item
    if old is not None and not old["36"]["adaptive"]["calls"][0]:
        return dict(
            dense=old["dense"],
            candidates=0,
            eligible=0,
            events=[],
            **{
                t: {name: old[t]["adaptive"] for name in ("previous", "amplitude", "strict", "adaptive")}
                for t in ("36", "54")
            },
        )
    if old is None:
        download((k, hashes))
        build(k)
    grid, data = features(k)
    with np.load(cache(k)) as f:
        dense = bool(f["dense"])
    return compare(k, grid, data, dense, old)


def compare(k, grid, data, dense, old=None):
    grids, d = policy(grid, data, read("vq-frozen"))
    p, base = grid
    ix = np.flatnonzero(base == 1)
    result = dict(dense=dense, candidates=len(ix), eligible=int(d["eligible"].sum()), events=[])
    t, y = reference(k)
    truth = []
    for tol in (36, 54):
        ref = labels(p, t, y, tol)
        valid = ref != 4
        missed = np.bincount(y, minlength=5)[:4] - np.bincount(ref, minlength=6)[:4]
        truth.append(ref[ix])
        row = {}
        for name, (peaks, pred) in grids.items():
            np.testing.assert_equal(peaks, p)
            if np.any((base != pred) & ~((base == 1) & (pred == 2))):
                raise ValueError("Unexpected change")
            cm = events(ref[valid], pred[valid], missed)
            row[name] = dict(cm=cm, calls=np.bincount(pred, minlength=7)[1:3])
        if old:
            for metric in ("cm", "calls"):
                np.testing.assert_equal(row["previous"][metric], old[str(tol)]["adaptive"][metric])
        result[str(tol)] = row
    for i in np.flatnonzero(grids["adaptive"][1][ix] == 2):
        result["events"].append(
            [
                int(p[ix[i]]),
                ROUTES[d["route"][i]],
                *["NSVFQU"[r[i]] for r in truth],
                *[float(d[k][i]) for k in FIELDS],
            ]
        )
    return result


def log(rows):
    text = StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(
        ["sample", "patient", "peak_360hz", "route", "reference_100ms", "reference_150ms", *FIELDS]
    )
    for role, records in rows.items():
        for k, r in sorted(records.items()):
            for event in r["events"]:
                w.writerow([role, k, *event])
    return text.getvalue()


def run():
    if read("vq-frozen")["sources"] != training():
        raise ValueError("Changed calibration")
    data = selection()
    verify(data)
    old = development()
    fresh = sorted(k for k, r in data["yield"].items() if r["sparse"])
    if not fresh or set(old) & set(fresh):
        raise ValueError("Invalid evaluation split")
    rows = {}
    with ProcessPoolExecutor(4) as cpu:
        for role, keys in (("development", sorted(old)), ("fresh", fresh)):
            jobs = [(k, old.get(k), data["records"].get(k)) for k in keys]
            rows[role] = dict(zip(keys, cpu.map(evaluate, jobs), strict=True))
            print(role, len(keys), flush=True)
    for k, r in rows["fresh"].items():
        for tol in ("36", "54"):
            for j, cls in enumerate("NSV"):
                if sum(r[tol]["previous"]["cm"][j]) != data["counts"][k][cls]:
                    raise ValueError("Reference count mismatch")
    sets = dict(rows, without_target={k: r for k, r in rows["development"].items() if k != TARGET})
    for arm in sorted(set(data["arms"].values())):
        sets[arm] = {k: r for k, r in rows["fresh"].items() if data["arms"][k] == arm}
    groups = {key: summarize(group) for key, group in sets.items() if group}
    save(REPORT / "vq-results.json", dict(sources=sources(), records=rows, groups=groups))
    for filename, render in (("vq-patients", table), ("vq-events", log)):
        (REPORT / (filename + ".csv")).write_text(render(rows), encoding="utf8", newline="")


if __name__ == "__main__":
    run()
