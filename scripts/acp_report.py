"""Replay complete local rescue timelines and account for every S withdrawal."""

import csv
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.acp_cache import cache, development, held
from scripts.acp_data import FILE, previous, selection, download
from scripts.pv_base import events as matrix
from scripts.qv_freeze import annotated
from scripts.msv_report import report, table
from scripts.psr_intervals import precision
from scripts.rsn_metrics import reference, align
from scripts.verify_assets import digest
from src.acp import TIMING, SHAPE
from src.acp_policy import policy
from src.research import REPORT, save


def sources():
    files = [
        FILE,
        REPORT / "lpr-followup.json",
        *[Path(f"src/{f}.py") for f in ("acp", "acp_policy", "lpr", "lpr_isolated", "lpr_policy")],
        *[
            Path(f"scripts/{f}.py")
            for f in (
                "acp_data",
                "acp_cache",
                "acp_report",
                "acp_review",
                "rsn_metrics",
                "pv_base",
                "qv_freeze",
                "msv_report",
                "psr_intervals",
            )
        ],
    ]
    return {f.as_posix(): digest(f) for f in files}


def score(k, hashes, old=None):
    download((k, hashes))
    with np.load(cache(k)) as data:
        a = dict(data)
    grids, d = policy(a)
    p = a["p"]
    t, y = reference(k)
    result = dict(
        candidates=len(a["query"]), dense=bool(a["dense"]), abstentions=int(d["suppress"].sum())
    )
    truth = []
    for tol in (36, 54):
        key = str(tol)
        row = {}
        # All variants use identical peaks, so one matching suffices for each tolerance.
        ref = align(p, t, y, tol)
        counts = np.bincount(ref, minlength=6)
        valid = (ref != 5) | annotated(p, t)
        missed = np.bincount(y, minlength=5)[:4] - counts[:4]
        truth.append(np.where(valid, ref, 4))
        for name, (q, pred) in grids.items():
            np.testing.assert_array_equal(p, q)
            cm = matrix(ref[valid], pred[valid], missed)
            row[name] = dict(
                cm=cm,
                matches=counts[:5],
                unmatched=counts[5],
                outside=(~valid).sum(),
                calls=np.bincount(pred, minlength=7)[1:3],
            )
            if name == "previous":
                if old is not None:
                    np.testing.assert_array_equal(cm, old[key]["adaptive"]["cm"])
                base = cm
            else:
                np.testing.assert_array_equal(cm[:, [0, 2, 3, 5, 6]], base[:, [0, 2, 3, 5, 6]])
                np.testing.assert_array_equal(cm.sum(1), base.sum(1))
                if (cm[:, 1] > base[:, 1]).any():
                    raise ValueError("Unexpected S addition")
        result[key] = row
    result["events"] = []
    for i in np.flatnonzero(d["suppress"]):
        j = a["query"][i]
        result["events"].append(
            [
                int(p[j]),
                str(d["reason"][i]),
                *["NSVFQU"[r[j]] for r in truth],
                *[round(float(a[f][i]), 6) for f in TIMING + SHAPE],
            ]
        )
    return result


def events(records):
    text = StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(
        [
            "sample",
            "patient",
            "peak_360hz",
            "reason",
            "reference_100ms",
            "reference_150ms",
            *TIMING,
            *SHAPE,
        ]
    )
    for role, rows in records.items():
        for k, r in sorted(rows.items()):
            for event in r["events"]:
                w.writerow([role, k, *event])
    return text.getvalue()


def summarize(rows):
    g = report(rows)
    for t in ("36", "54"):
        s = g[t]["adaptive"]["S"]
        s["precision_gain"] = precision(rows, t)
        drop = np.array(
            [
                np.array(r[t]["previous"]["cm"])[:, 1] - np.array(r[t]["adaptive"]["cm"])[:, 1]
                for r in rows.values()
            ]
        )
        fp = drop.sum(1) - drop[:, 1]
        idx = np.random.default_rng(42).integers(len(fp), size=(10000, len(fp)))
        s.update(
            fp_reduced=int(fp.sum()),
            patients_improved=int((fp > 0).sum()),
            fp_without_largest=int(fp.sum() - fp.max()),
            fp_reduction_per_patient_ci=np.percentile(fp[idx].mean(1), [2.5, 97.5]),
        )
    return g


def groups(records):
    return {
        name: summarize(rows)
        for name, rows in dict(
            records, without_target={k: r for k, r in records["development"].items() if k != "p02571"}
        ).items()
    }


if __name__ == "__main__":
    prior = previous()
    fresh = selection()["records"]
    rows = dict(
        development={k: score(k, prior[k], r) for k, r in development().items()},
        held={k: score(k, fresh[k]) for k in held()},
    )
    save(REPORT / "acp-results.json", dict(sources=sources(), groups=groups(rows), records=rows))
    (REPORT / "acp-patients.csv").write_text(table(rows), encoding="utf-8", newline="")
    (REPORT / "acp-events.csv").write_text(events(rows), encoding="utf-8", newline="")
