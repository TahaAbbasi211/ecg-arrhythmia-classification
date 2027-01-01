"""Audit every residual S call using paired native timelines and two reference windows."""

import csv
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.amv_freeze import split, sources
from scripts.amv_cache import load, TARGETS
from scripts.amv_data import initial
from scripts.acp_report import summarize, table
from scripts.dro_report import read
from scripts.lpr_audit import labels
from scripts.nqr_guard_report import audit
from scripts.rsn_metrics import measure
from scripts.verify_assets import digest
from src.amv import policy, ROUTES, VIEWS
from src.research import REPORT, save


def evaluate(k, cfg, w, role, baseline=None):
    data = load(k)
    p, pred, t, y = (data[n] for n in ("p", "pred", "t", "y"))
    peaks = data["peaks"]
    (_, out), info = policy((p, pred), peaks, data["x"], data["ok"], cfg)
    selected = info["active"]
    np.testing.assert_array_equal(p[out != pred], peaks[selected])
    eligible = info["candidate"].any(axis=1)
    raw = (info["candidate"] & (info["margin"] + info["uncertainty"][:, None] > 0)).any(axis=1)
    row = dict(dense=True, candidates=len(peaks), eligible=eligible.sum(), changes=peaks[selected])
    for tol in ("36", "54"):
        refs = data["ref" + tol]
        np.testing.assert_array_equal(labels(p, t, y, int(tol))[pred == 1], refs)
        row[tol] = {}
        for name, calls in (("previous", pred), ("adaptive", out)):
            cm = measure(p, t, y, int(tol), calls)["cm"]
            row[tol][name] = dict(cm=cm, calls=[(calls == c).sum() for c in (1, 2)])
        before = row[tol]["previous"]
        if baseline is not None:
            np.testing.assert_equal(before, baseline[tol]["adaptive"])
        delta = np.bincount(refs[selected], minlength=6)
        delta[4] = 0
        check = before["cm"].copy()
        check[:, 1] -= delta
        check[:, 2] += delta
        np.testing.assert_equal(check, row[tol]["adaptive"]["cm"])
        hit = refs == 2
        row[tol]["coverage"] = dict(
            missed=hit.sum(),
            prior=(hit & data["prior"]).sum(),
            proposed=(hit & eligible).sum(),
            raw=np.bincount(refs[raw], minlength=6),
            accepted=np.bincount(refs[selected], minlength=6),
        )
    for j, peak in enumerate(peaks):
        b = info["route"][j]
        detail = (
            [ROUTES[b], *info["views"][j, b], info["uncertainty"][j], info["margin"][j, b]]
            if eligible[j]
            else [""] * (len(VIEWS) + 3)
        )
        w.writerow(
            [
                role,
                k,
                peak,
                *["NSVFQU"[data["ref" + tol][j]] for tol in ("36", "54")],
                int(data["prior"][j]),
                int(eligible[j]),
                *detail,
                int(raw[j]),
                int(selected[j]),
            ]
        )
    return row


def summary(rows):
    # Keep diagnostic fields separate from the classifier names in paired metrics.
    clean = {
        k: dict(r, **{t: {a: r[t][a] for a in ("previous", "adaptive")} for t in ("36", "54")})
        for k, r in rows.items()
    }
    result = summarize(clean)
    for t in ("36", "54"):
        coverage = [r[t]["coverage"] for r in rows.values()]
        result[t]["coverage"] = {n: np.sum([r[n] for r in coverage], axis=0) for n in coverage[0]}
        result[t]["patients_with_opportunities"] = {
            n: sum(int(r[n] > 0) for r in coverage) for n in ("missed", "prior", "proposed")
        }
    return result


def run():
    cfg = read("amv-frozen")
    if cfg["sources"] != sources():
        raise ValueError("Changed rules")
    old, held = split()
    baseline = {k: r for g in audit().values() for k, r in g.items()}
    if baseline.keys() != old.keys():
        raise ValueError("Missing prior record")
    stream = StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(
        [
            "sample",
            "patient",
            "peak_360hz",
            "reference_100ms",
            "reference_150ms",
            "prior_candidate",
            "candidate",
            "route",
            *VIEWS,
            "uncertainty",
            "margin",
            "without_uncertainty",
            "changed",
        ]
    )
    records = {}
    counts = initial()["counts"]
    for role, group in (("development", old), ("held", held)):
        rows = {}
        for k in group:
            row = evaluate(k, cfg, w, role, baseline.get(k))
            if role == "held":
                for t in ("36", "54"):
                    np.testing.assert_equal(
                        row[t]["previous"]["cm"].sum(1)[:3], [counts[k][c] for c in "NSV"]
                    )
            rows[k] = row
        records[role] = rows
        print(role, len(rows), flush=True)
    panels = dict(
        records, without_targets={k: r for k, r in records["development"].items() if k not in TARGETS}
    )
    files = [
        Path("scripts/amv_report.py"),
        Path("scripts/amv_held.py"),
        REPORT / "amv-frozen.json",
        REPORT / "nqr-guard-summary.json",
    ]
    save(
        REPORT / "amv-results.json",
        dict(
            sources={f.as_posix(): digest(f) for f in files},
            records=records,
            groups={n: summary(g) for n, g in panels.items()},
        ),
    )
    (REPORT / "amv-patients.csv").write_text(table(records), encoding="utf8", newline="")
    (REPORT / "amv-events.csv").write_text(stream.getvalue(), encoding="utf8", newline="")


if __name__ == "__main__":
    run()
