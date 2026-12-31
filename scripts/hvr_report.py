"""Compare high variability corrections to guarded ACE on complete timelines."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import numpy as np
from scripts.acp_cache import cache
from scripts.acp_report import summarize, table
from scripts.dro_report import read
from scripts.hvr_calibrate import development, sources as calibration_sources, TARGETS
from scripts.hvr_data import selection, rank, history, FILE, download
from scripts.lpr_audit import labels
from scripts.pv_base import events
from scripts.rsn_metrics import reference
from scripts.verify_assets import digest
from src.hvr import policy, decide, FIELDS
from src.research import save, REPORT, RUN

DEV = RUN / "hvr-development.json"


def sources():
    paths = [
        Path("scripts/hvr_report.py"),
        Path("scripts/hvr_data.py"),
        REPORT / "hvr-frozen.json",
        Path("scripts/rsn_metrics.py"),
        Path("scripts/lpr_audit.py"),
        Path("scripts/pv_base.py"),
        Path("scripts/acp_report.py"),
        Path("scripts/msv_report.py"),
    ]
    return {p.as_posix(): digest(p) for p in paths}


def evaluate(k, hashes, frozen, old=None):
    download((k, hashes))
    with np.load(cache(k)) as f:
        dense = bool(f["dense"])
        grids, d = policy(dict(f), frozen)
    p, base = grids["previous"]
    grids["pessimistic"] = decide(grids["previous"], d, frozen["pessimistic"])["adaptive"]
    ix = np.flatnonzero(base == 1)
    changed = grids["adaptive"][1][ix] == 0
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
            if np.any((base != pred) & ~((base == 1) & (pred == 0))):
                raise ValueError("Unexpected change")
            cm = events(ref[valid], pred[valid], missed)
            row[name] = dict(cm=cm, calls=np.bincount(pred, minlength=7)[1:3])
        if old:
            np.testing.assert_equal(row["previous"]["cm"], old[str(tol)]["adaptive"]["cm"])
            np.testing.assert_equal(row["previous"]["calls"], old[str(tol)]["adaptive"]["calls"])
        result[str(tol)] = row
    for i in np.flatnonzero(changed):
        result["events"].append(
            [int(p[ix[i]]), *["NSVFQU"[r[i]] for r in truth], *[float(d[k][i]) for k in FIELDS]]
        )
    return result


def log(rows):
    text = StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(["sample", "patient", "peak_360hz", "reference_100ms", "reference_150ms", *FIELDS])
    for role, records in rows.items():
        for k, r in sorted(records.items()):
            for event in r["events"]:
                w.writerow([role, k, *event])
    return text.getvalue()


def groups(rows, arms):
    sets = dict(rows)
    sets["without_targets"] = {k: r for k, r in rows["development"].items() if k not in TARGETS}
    for name in ("mixed", "negative"):
        sets[name] = {
            k: r for k, r in rows["fresh"].items() if (arms[k] == "negative") == (name == "negative")
        }
    return {key: summarize(group) for key, group in sets.items() if group}


def verify(data, prior):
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


def run(dev):
    frozen = read("hvr-frozen")
    if frozen["sources"] != calibration_sources():
        raise ValueError("Changed calibration")
    prior = history()
    if dev:
        development_rows = {}
        for i, (k, r) in enumerate(development().items(), 1):
            development_rows[k] = evaluate(k, prior[k], frozen, r)
            if i % 40 == 0:
                print(i, flush=True)
        save(DEV, dict(sources=sources(), rows=development_rows))
        return
    earlier = json.loads(DEV.read_text())
    if earlier["sources"] != sources():
        raise ValueError("Rebuild development comparison")
    data = selection()
    verify(data, prior)
    fresh = {k: evaluate(k, data["records"][k], frozen) for k, r in data["yield"].items() if r["sparse"]}
    if not fresh:
        raise ValueError("No eligible fresh patients")
    rows = dict(development=earlier["rows"], fresh=fresh)
    save(
        REPORT / "hvr-results.json",
        dict(
            sources=sources() | {FILE.as_posix(): digest(FILE)},
            records=rows,
            groups=groups(rows, data["arms"]),
        ),
    )
    for filename, render in (("hvr-patients", table), ("hvr-events", log)):
        (REPORT / (filename + ".csv")).write_text(render(rows), encoding="utf8", newline="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    run(parser.parse_args().development)
