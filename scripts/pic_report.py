"""Audit native peak-aligned decisions at 100 and 150 ms against extended CMR."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
from io import StringIO
import numpy as np
from scripts.cmr_cache import build
from scripts.cmr_data import initial
from scripts.pic_cache import residual, TARGETS, read
from scripts.pic_train import split, sources
from scripts.acp_report import summarize, table
from scripts.lpr_audit import labels
from scripts.rsn_metrics import measure
from scripts.verify_assets import digest
from src.pic import policy, GROUPS
from src.research import REPORT, save

HEADER = (
    "sample",
    "patient",
    "peak_360hz",
    "reference_100ms",
    "reference_150ms",
    "eligible",
    "group",
    "local",
    "metric",
    "advantage",
    "dispersion",
    "margin",
    "strict",
    "changed",
)


def setup():
    global frozen, base, extra
    frozen, base, extra = (read(name) for name in ("pic-frozen", "cmr-frozen", "cmr-extension"))


def audit(item):
    role, k = item
    if role == "held":
        build(k)
    d, (p, pred, t, y) = residual(k, base, extra)
    (_, out), info = policy((p, pred), d["peaks"], d["x"], d["ok"], d["patient"], frozen)
    active = info["active"]
    np.testing.assert_equal(p[out != pred], d["peaks"][active])
    row = dict(
        dense=True, candidates=len(active), eligible=info["eligible"].sum(), changes=p[out != pred]
    )
    for key in ("36", "54"):
        refs = d["ref" + key]
        np.testing.assert_equal(labels(p, t, y, int(key))[pred == 1], refs)
        before = measure(p, t, y, int(key), pred)["cm"]
        counts = np.bincount(refs, minlength=6)
        counts[4] = 0
        np.testing.assert_equal(counts, before[:, 1])
        row[key] = dict(previous=dict(cm=before, calls=[(pred == c).sum() for c in (1, 2)]))
        for name, accepted in (("adaptive", active), ("strict", info["strict"])):
            change = np.bincount(refs[accepted], minlength=6)
            change[4] = 0
            cm = before.copy()
            cm[:, 1] -= change
            cm[:, 2] += change
            revised = pred.copy()
            revised[np.flatnonzero(pred == 1)[accepted]] = 2
            if accepted.any():
                np.testing.assert_equal(cm, measure(p, t, y, int(key), revised)["cm"])
            row[key][name] = dict(cm=cm, calls=[(revised == c).sum() for c in (1, 2)])
        row["audit" + key] = dict(
            missed=(refs == 2).sum(),
            scored=((refs == 2) & info["eligible"]).sum(),
            accepted=np.bincount(refs[active], minlength=6),
            strict=np.bincount(refs[info["strict"]], minlength=6),
        )
    stream = StringIO()
    w = csv.writer(stream, lineterminator="\n")
    for j, peak in enumerate(d["peaks"]):
        w.writerow(
            [
                role,
                k,
                peak,
                *["NSVFQU"[d["ref" + tol][j]] for tol in ("36", "54")],
                int(info["eligible"][j]),
                GROUPS[info["group"][j]],
                *[info[n][j] for n in ("local", "metric", "advantage", "dispersion", "margin")],
                int(info["strict"][j]),
                int(active[j]),
            ]
        )
    return row, stream.getvalue()


def summary(rows):
    report = summarize(rows)
    report["eligible"] = sum(r["eligible"] for r in rows.values())
    for tol in ("36", "54"):
        audits = [r["audit" + tol] for r in rows.values()]
        report[tol]["coverage"] = {n: np.sum([r[n] for r in audits], axis=0) for n in audits[0]}
        report[tol]["patients_with_opportunities"] = {
            n: sum(int(r[n] > 0) for r in audits) for n in ("missed", "scored")
        }
    return report


def verify(rows):
    with (REPORT / "cmr-extended-patients.csv").open(newline="") as stream:
        seen = set()
        for e in csv.DictReader(stream):
            k = e["patient"]
            cm = rows[k]["36" if e["tolerance_ms"] == "100" else "54"]["previous"]["cm"]
            i = "NSV".index(e["class"])
            np.testing.assert_equal(
                [cm[i, i], cm[:, i].sum() - cm[i, i], cm[i].sum()],
                [int(e[n]) for n in ("adaptive_tp", "adaptive_fp", "references")],
            )
            seen.add(k)
    if seen != rows.keys():
        raise ValueError("Missing prior patient")


def run():
    cfg = read("pic-frozen")
    if cfg["sources"] != sources():
        raise ValueError("Changed frozen sources")
    old, held = split(cfg["model"])
    records = {}
    lines = [",".join(HEADER) + "\n"]
    counts = initial()["counts"]
    with ProcessPoolExecutor(4, initializer=setup) as pool:
        for role, group in (("held", held), ("development", old)):
            rows = {}
            jobs = [(role, k) for k in group]
            for k, (row, stream) in zip(group, pool.map(audit, jobs), strict=True):
                if role == "held":
                    for tol in ("36", "54"):
                        np.testing.assert_equal(
                            row[tol]["previous"]["cm"].sum(1)[:3], [counts[k][c] for c in "NSV"]
                        )
                rows[k] = row
                lines.append(stream)
            print(role, len(rows), flush=True)
            records[role] = rows
    verify(records["development"])
    panels = dict(
        records, without_targets={k: r for k, r in records["development"].items() if k not in TARGETS}
    )
    files = [
        Path("scripts/pic_report.py"),
        REPORT / "pic-frozen.json",
        REPORT / "cmr-extended-patients.csv",
        Path("scripts/rsn_metrics.py"),
    ]
    save(
        REPORT / "pic-results.json",
        dict(
            sources={f.as_posix(): digest(f) for f in files},
            records=records,
            groups={n: summary(g) for n, g in panels.items()},
        ),
    )
    (REPORT / "pic-events.csv").write_text("".join(lines), encoding="utf8", newline="")
    (REPORT / "pic-patients.csv").write_text(table(records), encoding="utf8", newline="")


if __name__ == "__main__":
    run()
