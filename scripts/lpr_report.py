"""Audit local decisions against the frozen pre-QRS screening policy."""

from pathlib import Path
import numpy as np
from scripts.msv_report import report, table
from scripts.psr_intervals import precision
from scripts.lpr_cache import cache, development, held
from scripts.lpr_data import FILE, selection, previous, download
from scripts.rsn_metrics import reference, measure
from scripts.verify_assets import digest
from src.lpr_policy import policy
from src.research import REPORT, save


def sources():
    files = [
        FILE,
        *[
            Path(f"src/{k}.py")
            for k in (
                "lpr",
                "lpr_policy",
                "psr",
                "psr_policy",
                "msv",
                "msv_policy",
                "msv_consensus",
                "rsn",
            )
        ],
        *[
            Path(f"scripts/{k}.py")
            for k in ("lpr_report", "lpr_review", "lpr_cache", "lpr_data", "msv_report", "rsn_metrics")
        ],
        Path("scripts/psr_intervals.py"),
        REPORT / "psr-results.json",
        REPORT / "psr-challenge.json",
    ]
    return {f.as_posix(): digest(f) for f in files}


def score(k, hashes, old=None, *, decide=policy):
    download((k, hashes))
    with np.load(cache(k)) as data:
        a = dict(data)
    grids, d = decide(a)
    times, y = reference(k)
    output = dict(
        candidates=int((a["baseline"] == 4).sum()),
        dense=bool(a["dense"]),
        measured_s=int(((a["baseline"] == 1) & (a["support"] > 0)).sum()),
        supported_x=int(((a["baseline"] == 4) & (a["support"] > 0)).sum()),
        repeated=d["repeated"],
        regular=int(d["regular"].sum()),
        abstentions=int(d["suppress"].sum()),
        recoveries=int(d["recover"].sum()),
    )
    if "extra" in d:
        output["extra"] = int(d["extra"].sum())
    for tol in (36, 54):
        key = str(tol)
        row = {}
        for name, (p, pred) in grids.items():
            current = measure(p, times, y, tol, pred)
            cm = current["cm"]
            row[name] = dict(**current, calls=np.bincount(pred, minlength=7)[1:3])
            if name == "previous":
                if old is not None:
                    np.testing.assert_array_equal(cm, old[key]["adaptive"]["cm"])
                base = cm
            else:
                np.testing.assert_array_equal(cm[:, [0, 2, 3, 5, 6]], base[:, [0, 2, 3, 5, 6]])
                np.testing.assert_array_equal(cm.sum(1), base.sum(1))
        output[key] = row
    return output


def groups(records):
    out = {name: report(rows) for name, rows in records.items()}
    out["without_target"] = report({k: r for k, r in records["development"].items() if k != "p02571"})
    for role, rows in records.items():
        for t in ("36", "54"):
            out[role][t]["adaptive"]["S"]["precision_gain"] = precision(rows, t)
    return out


if __name__ == "__main__":
    prior = previous()
    fresh = selection()["records"]
    rows = dict(
        development={k: score(k, prior[k], r) for k, r in development().items()},
        held={k: score(k, fresh[k]) for k in held()},
    )
    save(REPORT / "lpr-results.json", dict(sources=sources(), groups=groups(rows), records=rows))
    (REPORT / "lpr-patients.csv").write_text(table(rows), encoding="utf-8", newline="")
