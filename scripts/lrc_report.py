"""Compare local rhythm contrast to ARM on identical, complete peak timelines."""

from io import StringIO
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scripts.acp_cache import cache
from scripts.acp_report import summarize, table
from scripts.lrc_train import development, sources as frozen_sources
from scripts.lrc_data import FILE, selection, history, download
from scripts.dro_report import read
from scripts.pv_base import events as matrix
from scripts.qv_freeze import annotated
from scripts.rsn_metrics import align, reference
from scripts.verify_assets import digest
from src.lrc import policy
from src.research import REPORT, RUN, save

FIELDS = (
    "segment",
    "size",
    "center",
    "spread",
    "density",
    "excursions",
    "recent",
    "rr",
    "nearby",
    "contrast",
    "shift",
    "threshold",
    "boundary",
    "adaptive",
)
DEV = RUN / "lrc-development.json"


def sources():
    paths = [
        FILE,
        REPORT / "lrc-frozen.json",
        Path("scripts/lrc_report.py"),
        Path("scripts/acp_report.py"),
        Path("scripts/lrc_data.py"),
        Path("scripts/arm_repeat.py"),
        Path("scripts/acp_repeat.py"),
        Path("scripts/acp_cache.py"),
        Path("scripts/msv_report.py"),
        Path("scripts/rsn_metrics.py"),
        Path("scripts/psr_intervals.py"),
        Path("src/acp_policy.py"),
    ]
    return {f.as_posix(): digest(f) for f in paths}


def score(k, hashes, frozen, old=None):
    download((k, hashes))
    with np.load(cache(k)) as data:
        a = dict(data)
    grids, d = policy(a, frozen)
    p, base = grids["previous"]
    query = np.flatnonzero(base == 1)
    t, y = reference(k)
    result = dict(
        candidates=int((base == 1).sum()),
        dense=bool(a["dense"]),
        eligible=int(d["eligible"].sum()),
        events=[],
    )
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
                "frequent" if d["frequent"][i] else "sparse",
                *["NSVFQU"[r[j]] for r in truth],
                *[float(d[f][i]) for f in FIELDS],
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
            *FIELDS,
        ]
    )
    for role, group in rows.items():
        for k, r in sorted(group.items()):
            for event in r["events"]:
                writer.writerow([role, k, *event])
    return stream.getvalue()


def groups(rows, arms):
    sets = dict(
        rows,
        without_targets={k: r for k, r in rows["development"].items() if k not in ("p02571", "p08330")},
    )
    sets["mixed"] = {k: r for k, r in rows["held"].items() if arms[k] != "negative"}
    for arm in sorted(set(arms.values())):
        sets[arm] = {k: r for k, r in rows["held"].items() if arms[k] == arm}
    return {name: summarize(group) for name, group in sets.items() if group}


def run(dev):
    frozen = read("lrc-frozen")
    if frozen["sources"] != frozen_sources():
        raise ValueError("Changed calibration inputs")
    if dev:
        hashes = history()
        rows = {k: score(k, hashes[k], frozen, r) for k, r in development().items()}
        save(
            DEV,
            dict(rows=rows, frozen=digest(REPORT / "lrc-frozen.json"), script=digest(Path(__file__))),
        )
        return
    prior = json.loads(DEV.read_text())
    if prior["frozen"] != digest(REPORT / "lrc-frozen.json") or prior["script"] != digest(
        Path(__file__)
    ):
        raise ValueError("Rebuild development results")
    data = selection()
    past = history()
    seen = {r["dat"] for r in past.values()}
    records = data["records"]
    if set(past) & set(records) or len({r["dat"] for r in records.values()} - seen) != len(records):
        raise ValueError("Repeated patient or waveform")
    if set(records) != set(data["yield"]):
        raise ValueError("Incomplete screen")
    held = {k: score(k, records[k], frozen) for k, v in data["yield"].items() if v["sparse"]}
    rows = dict(development=prior["rows"], held=held)
    result = dict(sources=sources(), groups=groups(rows, data["arms"]), records=rows)
    save(REPORT / "lrc-results.json", result)
    (REPORT / "lrc-patients.csv").write_text(table(rows), encoding="utf-8", newline="")
    (REPORT / "lrc-events.csv").write_text(events(rows), encoding="utf-8", newline="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    run(parser.parse_args().development)
