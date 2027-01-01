"""Audit residual calls and re-match altered native timelines against both reference windows."""

from concurrent.futures import ProcessPoolExecutor
import csv
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.cmr_freeze import sources, split
from scripts.cmr_cache import build, cached, TARGETS
from scripts.cmr_data import read, initial
from scripts.acp_report import summarize, table
from scripts.rsn_metrics import measure
from scripts.lpr_audit import labels
from scripts.verify_assets import digest
from src.cmr import ROUTES, policy
from src.research import REPORT, save

HEADER = [
    "sample",
    "patient",
    "peak_360hz",
    "reference_100ms",
    "reference_150ms",
    "prior_candidate",
    "eligible",
    "route",
    "score",
    "uncertainty",
    "margin",
    "confidence",
    "unpenalized",
    "changed",
]


def evaluate(job):
    role, k, prior, cfg = job
    if prior is None:
        build(k)
    d = cached(k)
    p, pred, t, y = (d[n] for n in ("p", "pred", "t", "y"))
    (_, after), e = policy((p, pred), d["peaks"], d["x"], d["ok"], cfg)
    selected = e["active"]
    np.testing.assert_equal(p[pred != after], d["peaks"][selected])
    row = dict(
        dense=True, candidates=len(selected), eligible=e["eligible"].sum(), changes=p[pred != after]
    )
    positive = (d["ref36"] == 2) & (d["ref54"] == 2)
    row["squared_error"] = np.square(e["confidence"][e["eligible"]] - positive[e["eligible"]]).sum()
    for tol in ("36", "54"):
        refs = d["ref" + tol]
        if prior is None or selected.any():
            np.testing.assert_equal(labels(p, t, y, int(tol))[pred == 1], refs)
        baseline = (
            prior[tol]["adaptive"]
            if prior is not None
            else dict(
                cm=measure(p, t, y, int(tol), pred)["cm"], calls=[(pred == c).sum() for c in (1, 2)]
            )
        )
        np.testing.assert_equal(baseline["calls"], [(pred == c).sum() for c in (1, 2)])
        counts = np.bincount(refs, minlength=6)
        counts[4] = 0
        cm = np.array(baseline["cm"])
        np.testing.assert_equal(counts, cm[:, 1])
        delta = np.bincount(refs[selected], minlength=6)
        delta[4] = 0
        cm[:, 1] -= delta
        cm[:, 2] += delta
        if selected.any():
            np.testing.assert_equal(cm, measure(p, t, y, int(tol), after)["cm"])
        row[tol] = dict(
            previous=baseline, adaptive=dict(cm=cm, calls=[(after == c).sum() for c in (1, 2)])
        )
        hit = refs == 2
        row["audit" + tol] = dict(
            missed=hit.sum(),
            prior=(hit & d["prior"]).sum(),
            eligible=(hit & e["eligible"]).sum(),
            raw=np.bincount(refs[e["unpenalized"]], minlength=6),
            accepted=np.bincount(refs[selected], minlength=6),
        )
    stream = StringIO()
    w = csv.writer(stream, lineterminator="\n")
    for i, peak in enumerate(d["peaks"]):
        detail = (
            [ROUTES[e["route"][i]], *[e[n][i] for n in ("score", "uncertainty", "margin", "confidence")]]
            if e["eligible"][i]
            else [""] * 5
        )
        w.writerow(
            [
                role,
                k,
                peak,
                *["NSVFQU"[d["ref" + tol][i]] for tol in ("36", "54")],
                int(d["prior"][i]),
                int(e["eligible"][i]),
                *detail,
                int(e["unpenalized"][i]),
                int(selected[i]),
            ]
        )
    return row, stream.getvalue()


def summary(rows):
    report = summarize(rows)
    eligible = sum(r["eligible"] for r in rows.values())
    report.update(
        eligible=eligible,
        brier=sum(r["squared_error"] for r in rows.values()) / eligible if eligible else None,
    )
    for tol in ("36", "54"):
        audits = [r["audit" + tol] for r in rows.values()]
        report[tol]["coverage"] = {n: np.sum([r[n] for r in audits], axis=0) for n in audits[0]}
        report[tol]["patients_with_opportunities"] = {
            n: sum(int(r[n] > 0) for r in audits) for n in ("missed", "prior", "eligible")
        }
    return report


def run():
    old, held = split()
    cfg = read("cmr-frozen")
    if cfg["sources"] != sources():
        raise ValueError("Frozen experiment changed")
    baseline = {k: r for g in read("amv-final")["records"].values() for k, r in g.items()}
    if baseline.keys() != old.keys():
        raise ValueError("Invalid previous group")
    counts = initial()["counts"]
    records = {}
    lines = [",".join(HEADER) + "\n"]
    with ProcessPoolExecutor(4) as pool:
        for role, group in (("development", old), ("held", held)):
            rows = {}
            jobs = [(role, k, baseline.get(k), cfg) for k in group]
            for k, (row, stream) in zip(group, pool.map(evaluate, jobs), strict=True):
                if role == "held":
                    for tol in ("36", "54"):
                        np.testing.assert_equal(
                            row[tol]["previous"]["cm"].sum(1)[:3], [counts[k][c] for c in "NSV"]
                        )
                rows[k] = row
                lines.append(stream)
            records[role] = rows
            print(role, len(rows), flush=True)
    panels = dict(
        records, without_targets={k: r for k, r in records["development"].items() if k not in TARGETS}
    )
    files = [
        Path("scripts/cmr_report.py"),
        REPORT / "cmr-frozen.json",
        Path("scripts/rsn_metrics.py"),
        Path("scripts/acp_report.py"),
    ]
    save(
        REPORT / "cmr-results.json",
        dict(
            sources={f.as_posix(): digest(f) for f in files},
            records=records,
            groups={n: summary(g) for n, g in panels.items()},
        ),
    )
    (REPORT / "cmr-patients.csv").write_text(table(records), encoding="utf8", newline="")
    (REPORT / "cmr-events.csv").write_text("".join(lines), encoding="utf8", newline="")


if __name__ == "__main__":
    run()
