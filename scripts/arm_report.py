"""Compare frozen rhythm decisions to ACP on identical, complete peak timelines."""

from io import StringIO
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scripts.acp_cache import cache
from scripts.acp_report import summarize, table
from scripts.arm_calibrate import development, sources as frozen_sources
from scripts.arm_data import FILE, manifest, used, download
from scripts.dro_report import read
from scripts.pv_base import events as matrix
from scripts.qv_freeze import annotated
from scripts.rsn_metrics import align, reference
from scripts.verify_assets import digest
from src.arm import policy
from src.research import REPORT, RUN, save

FIELDS = ("recent", "mad", "coupling", "ratio", "similarity", "compact", "scale")
DEV = RUN / "arm-development.json"


def sources():
    paths = [
        FILE,
        REPORT / "arm-frozen.json",
        Path("scripts/arm_report.py"),
        Path("scripts/acp_report.py"),
        Path("scripts/acp_repeat.py"),
        Path("scripts/acp_cache.py"),
        Path("scripts/msv_report.py"),
        Path("scripts/rsn_metrics.py"),
        Path("scripts/psr_intervals.py"),
        Path("src/acp_policy.py"),
    ]
    return {f.as_posix(): digest(f) for f in paths}


def score(k, hashes, threshold, old=None):
    download((k, hashes))
    with np.load(cache(k)) as data:
        a = dict(data)
    grids, d = policy(a, threshold)
    p, base = grids["previous"]
    query = a["query"]
    t, y = reference(k)
    result = dict(candidates=int((base == 1).sum()), dense=bool(a["dense"]), events=[])
    truth = []
    for tol in (36, 54):
        key = str(tol)
        ref = align(p, t, y, tol)
        valid = (ref != 5) | annotated(p, t)
        missed = np.bincount(y, minlength=5)[:4] - np.bincount(ref, minlength=6)[:4]
        truth.append(np.where(valid, ref, 4))
        row = {}
        for name, (q, pred) in grids.items():
            np.testing.assert_array_equal(p, q)
            if ((pred != base) & ~((base == 1) & (pred == 4))).any():
                raise ValueError("Invalid label change")
            cm = matrix(ref[valid], pred[valid], missed)
            row[name] = dict(cm=cm, calls=np.bincount(pred, minlength=7)[1:3])
            if name == "previous" and old is not None:
                np.testing.assert_array_equal(cm, old[key]["adaptive"]["cm"])
                np.testing.assert_array_equal(row[name]["calls"], old[key]["adaptive"]["calls"])
        result[key] = row
    for i in np.flatnonzero(d["suppress"]):
        j = query[i]
        result["events"].append(
            [
                int(p[j]),
                str(d["reason"][i]),
                *["NSVFQU"[r[j]] for r in truth],
                float(d["floor"]),
                float(d["score"][i]),
                *[float(a[f][i]) for f in FIELDS],
            ]
        )
    return result


def events(rows):
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "sample",
            "patient",
            "peak_360hz",
            "route",
            "reference_100ms",
            "reference_150ms",
            "floor",
            "score",
            *FIELDS,
        ]
    )
    for role, group in rows.items():
        for k, r in sorted(group.items()):
            for event in r["events"]:
                writer.writerow([role, k, *event])
    return stream.getvalue()


def groups(rows, arms):
    sets = dict(rows, without_target={k: r for k, r in rows["development"].items() if k != "p02571"})
    for arm in sorted(set(arms.values())):
        sets[arm] = {k: r for k, r in rows["held"].items() if arms[k] == arm}
    return {name: summarize(group) for name, group in sets.items() if group}


def run(dev):
    frozen = read("arm-frozen")
    if frozen["sources"] != frozen_sources():
        raise ValueError("Changed calibration inputs")
    threshold = frozen["threshold"]
    if dev:
        hashes = used()
        rows = {k: score(k, hashes[k], threshold, r) for k, r in development().items()}
        save(
            DEV,
            dict(rows=rows, frozen=digest(REPORT / "arm-frozen.json"), script=digest(Path(__file__))),
        )
        return
    prior = json.loads(DEV.read_text())
    if prior["frozen"] != digest(REPORT / "arm-frozen.json") or prior["script"] != digest(
        Path(__file__)
    ):
        raise ValueError("Rebuild development results")
    data = manifest()
    history = used()
    seen = {r["dat"] for r in history.values()}
    records = data["records"]
    if set(history) & set(records) or len({r["dat"] for r in records.values()} - seen) != len(records):
        raise ValueError("Repeated patient or waveform")
    if set(records) != set(data["yield"]):
        raise ValueError("Incomplete screen")
    held = {k: score(k, records[k], threshold) for k, v in data["yield"].items() if v["sparse"]}
    rows = dict(development=prior["rows"], held=held)
    result = dict(sources=sources(), groups=groups(rows, data["arms"]), records=rows)
    # Keep the matrices available for every variant without deeply indented arrays.
    (REPORT / "arm-results.json").write_text(
        json.dumps(result, allow_nan=False, default=lambda v: v.tolist(), separators=(",", ":")),
        encoding="utf8",
    )
    (REPORT / "arm-patients.csv").write_text(table(rows), encoding="utf-8", newline="")
    (REPORT / "arm-events.csv").write_text(events(rows), encoding="utf-8", newline="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    run(parser.parse_args().development)
