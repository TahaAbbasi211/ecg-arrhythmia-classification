"""Audit unchanged timelines and every S-to-V decision against both tolerances."""

import csv
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.acp_report import summarize, table
from scripts.dro_report import read
from scripts.ibv_cache import TARGETS, development, dataset, residual
from scripts.mcg_report import fresh as preceding, compare as preceding_comparison
from scripts.ibv_data import selection, verify, initial, FILE
from scripts.ibv_train import sources as calibration
from scripts.rsn_metrics import measure
from scripts.verify_assets import digest
from scripts.rsn_baseline import load
from scripts.msv_cache import file
from src.ibv_features import extract
from src.ibv_retrieval import retrieve
from src.ibv import policy, ROUTES, FIELDS
from src.research import REPORT, save


def sources():
    paths = [
        FILE,
        REPORT / "ibv-frozen.json",
        REPORT / "ibv-bank.json",
        *[
            Path(f"scripts/{k}.py")
            for k in (
                "ibv_report",
                "mcg_report",
                "arf_report",
                "lav_report",
                "vq_report",
                "acp_report",
                "rsn_metrics",
                "lpr_audit",
                "msv_report",
                "psr_intervals",
            )
        ],
    ]
    return {p.as_posix(): digest(p) for p in paths}


def fresh(k, hashes):
    old, d, raw = preceding(k, hashes)
    p, pred, t, y = raw
    baseline = preceding_comparison(old, d, read("mcg-frozen"), raw)
    (p, pred), d = residual((p, pred), d)
    with np.load(file(k)) as f:
        record = extract(*load(k), dict(f), p[pred == 1])
    record.update(retrieve(record, k, read("ibv-bank")))
    record.update(peaks=p[pred == 1], ref36=d["ref36"], ref54=d["ref54"])
    return baseline, record, (p, pred, t, y)


def compare(old, d, frozen, raw=None):
    peaks = d["peaks"]
    grids, e = policy((peaks, np.ones(len(peaks), int)), d, frozen)
    changed = grids["adaptive"][1] == 2
    row = dict(
        dense=old["dense"],
        candidates=len(peaks),
        eligible=int(e["eligible"].sum()),
        events=[],
        opportunities=[],
    )
    for tol in ("36", "54"):
        previous = old[tol]["adaptive"]
        y = d["ref" + tol]
        counts = np.bincount(y, minlength=6)
        counts[4] = 0
        baseline = np.array(previous["cm"])
        np.testing.assert_equal(counts, baseline[:, 1])
        if previous["calls"][0] != len(peaks):
            raise ValueError("S count mismatch")
        row[tol] = {"previous": previous}
        for name, (_, out) in grids.items():
            if name == "previous":
                continue
            active = out == 2
            delta = np.bincount(y[active], minlength=6)
            delta[4] = 0
            cm = baseline.copy()
            cm[:, 1] -= delta
            cm[:, 2] += delta
            calls = np.array(previous["calls"]) + np.array([-1, 1]) * active.sum()
            row[tol][name] = dict(cm=cm, calls=calls)
        if raw is not None:
            p, pred, t, truth = raw
            out = pred.copy()
            out[out == 1] = grids["adaptive"][1]
            np.testing.assert_equal(
                measure(p, t, truth, int(tol), out)["cm"], row[tol]["adaptive"]["cm"]
            )
    opportunity = (d["ref36"] == 2) | (d["ref54"] == 2)
    for i in np.flatnonzero(changed | opportunity):
        route = ROUTES[e["route"][i]] if e["eligible"][i] else "blocked"
        event = [
            int(peaks[i]),
            route,
            *["NSVFQU"[d["ref" + t][i]] for t in ("36", "54")],
            *[float(e[k][i]) if e["eligible"][i] or k not in ("score", "limit") else "" for k in FIELDS],
        ]
        if changed[i]:
            row["events"].append(event)
        if opportunity[i]:
            row["opportunities"].append(event)
    return row


def log(rows):
    text = StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(
        [
            "sample",
            "patient",
            "peak_360hz",
            "route",
            "reference_100ms",
            "reference_150ms",
            *FIELDS,
            "changed",
        ]
    )
    for role, records in rows.items():
        for k, r in sorted(records.items()):
            events = {e[0]: e for e in r["opportunities"] + r["events"]}
            for _, event in sorted(events.items()):
                w.writerow([role, k, *event, int(event in r["events"])])
    return text.getvalue()


def run():
    frozen = read("ibv-frozen")
    if frozen["sources"] != calibration():
        raise ValueError("Changed calibration")
    data = selection()
    verify(data)
    bank = read("lav-bank")
    archive = read("ibv-bank")
    d = dataset()
    d = {k: v[~d["donor"]] for k, v in d.items()}
    d.update(retrieve(d, d["patient"], archive))
    dev = {}
    for k, old in development().items():
        ix = np.flatnonzero(d["patient"] == k)
        dev[k] = compare(old, {n: v[ix] for n, v in d.items()}, frozen)
    new = {}
    counts = initial()["counts"]
    for k, r in data["yield"].items():
        if r["sparse"]:
            old, record, raw = fresh(k, data["records"][k])
            new[k] = compare(old, record, frozen, raw)
            for j, c in enumerate("NSV"):
                if sum(old["36"]["adaptive"]["cm"][j]) != counts[k][c]:
                    raise ValueError("Reference count mismatch")
    if not new or set(dev) & set(new) or set(new) & (set(bank["patient"]) | set(archive["patient"])):
        raise ValueError("Invalid patient split")
    rows = dict(development=dev, fresh=new)
    groups = dict(rows, without_target={k: r for k, r in dev.items() if k not in TARGETS})
    for name in sorted(set(data["arms"].values())):
        subset = {k: r for k, r in new.items() if data["arms"][k] == name}
        if subset:
            groups[name] = subset
    save(
        REPORT / "ibv-results.json",
        dict(sources=sources(), records=rows, groups={k: summarize(v) for k, v in groups.items()}),
    )
    for name, render in (("patients", table), ("events", log)):
        (REPORT / f"ibv-{name}.csv").write_text(render(rows), encoding="utf8", newline="")


if __name__ == "__main__":
    run()
