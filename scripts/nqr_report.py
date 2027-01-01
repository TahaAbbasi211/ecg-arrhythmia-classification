"""Audit unchanged peak sequences, full references and paired native decisions."""

import csv
import json
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.acp_report import summarize, table
from scripts.nqr_cache import TARGETS, development, row as restore
from scripts.cpt_strict import groups as prior_groups
from concurrent.futures import ProcessPoolExecutor
from scripts.nqr_data import FILE, select, initial
from scripts.nqr_train import sources as calibration
from scripts.dro_report import read
from scripts.rsn_metrics import measure
from scripts.verify_assets import digest
from src.nqr import policy, FIELDS, ROUTES
from src.research import REPORT, save


def sources():
    files = [
        Path(f"scripts/{k}.py")
        for k in (
            "nqr_report",
            "nqr_held",
            "cpt_strict",
            "rsn_metrics",
            "msv_report",
            "acp_report",
            "lpr_audit",
        )
    ]
    files.extend(
        [REPORT / "nqr-frozen.json", REPORT / "cpt-results.json", REPORT / "cpt-replication.json", FILE]
    )
    return {f.as_posix(): digest(f) for f in files}


def audit(k, frozen):
    x, (p, pred, times, yref) = restore(k)
    grids, e = policy((p, pred), x["peaks"], x["x"], x["ok"], frozen)
    row = dict(
        dense=True,
        candidates=len(x["peaks"]),
        eligible=int(e["eligible"].sum()),
        events=[],
        opportunities=[],
    )
    change = grids["adaptive"][1][pred == 1] == 2
    for t in ("36", "54"):
        y = x["ref" + t]
        baseline = measure(p, times, yref, int(t), pred)["cm"]
        counts = np.bincount(y, minlength=6)
        counts[4] = 0
        np.testing.assert_equal(counts, baseline[:, 1])
        row[t] = {}
        for name, (_, out) in grids.items():
            active = out[pred == 1] == 2
            delta = np.bincount(y[active], minlength=6)
            delta[4] = 0
            cm = baseline.copy()
            cm[:, 1] -= delta
            cm[:, 2] += delta
            if name == "adaptive":
                np.testing.assert_equal(cm, measure(p, times, yref, int(t), out)["cm"])
            row[t][name] = dict(cm=cm, calls=[int((out == c).sum()) for c in (1, 2)])
    opportunity = (x["ref36"] == 2) | (x["ref54"] == 2)
    for i in np.flatnonzero(change | opportunity):
        event = [
            int(x["peaks"][i]),
            ROUTES[e["route"][i]] if e["eligible"][i] else "blocked",
            *["NSVFQU"[x["ref" + t][i]] for t in ("36", "54")],
            *[float(e[n][i]) if e["eligible"][i] or n not in ("score", "limit") else "" for n in FIELDS],
        ]
        if change[i]:
            row["events"].append(event)
        if opportunity[i]:
            row["opportunities"].append(event)
    return row


def log(groups):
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
    for role, rows in groups.items():
        for k, r in sorted(rows.items()):
            events = {e[0]: e for e in r["opportunities"] + r["events"]}
            for _, e in sorted(events.items()):
                w.writerow([role, k, *e, int(e in r["events"])])
    return text.getvalue()


def verify_split(frozen):
    held = json.loads(FILE.read_text())
    if held != select() or frozen["sources"] != calibration():
        raise ValueError("Frozen experiment changed")
    groups = dict(development=development(), fresh=held["records"])
    all_keys = [k for g in groups.values() for k in g]
    hashes = [r["hashes"]["dat"] for g in groups.values() for r in g.values()]
    if (
        len(set(all_keys)) != len(all_keys)
        or len(set(hashes)) != len(hashes)
        or set(all_keys) & set(frozen["model"]["patients"])
    ):
        raise ValueError("Patient or waveform overlap")
    return groups


def run():
    frozen = read("nqr-frozen")
    groups = verify_split(frozen)
    prior = {k: r for g in prior_groups().values() for k, r in g.items()}
    counts = initial()["counts"]
    records = {}
    with ProcessPoolExecutor(3) as pool:
        for role, group in groups.items():
            records[role] = {}
            for k, r in zip(group, pool.map(audit, group, [frozen] * len(group)), strict=True):
                for t in ("36", "54"):
                    before = r[t]["previous"]
                    if role == "development":
                        np.testing.assert_equal(before, prior[k][t]["adaptive"])
                    else:
                        np.testing.assert_equal(before["cm"].sum(1)[:3], [counts[k][c] for c in "NSV"])
                records[role][k] = r
                if len(records[role]) % 20 == 0:
                    print(role, len(records[role]), flush=True)
    panels = dict(
        records, without_targets={k: r for k, r in records["development"].items() if k not in TARGETS}
    )
    save(
        REPORT / "nqr-results.json",
        dict(sources=sources(), records=records, groups={k: summarize(v) for k, v in panels.items()}),
    )
    for name, render in (("patients", table), ("events", log)):
        (REPORT / f"nqr-{name}.csv").write_text(render(records), encoding="utf8", newline="")


if __name__ == "__main__":
    run()
