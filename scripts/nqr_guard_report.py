"""Audit guarded outcomes and withheld decisions separately by cohort."""

import csv
from io import StringIO
from pathlib import Path
from scripts.nqr_strict import groups
from scripts.nqr_guard import allowed, apply_guard, table, log, summarize
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.research import REPORT, save


def sources():
    files = [Path(f"scripts/nqr_{k}.py") for k in ("guard", "guard_report", "guard_review", "strict")]
    files.extend(
        REPORT / f"nqr-{k}.json" for k in ("guard", "strict", "results", "replication", "replay")
    )
    files.append(Path("src/nqr_guard.py"))
    return {f.as_posix(): digest(f) for f in files}


def audit():
    prior = groups()
    replay = read("nqr-replay")["records"]
    rows = {}
    for role, records in prior.items():
        rows[role] = {}
        for k, r in records.items():
            strict = [e[0] for e in r["events"]]
            if strict != replay.get(k, {}).get("strict", []):
                raise ValueError("Earlier waveform replay mismatch")
            row = apply_guard(r)
            row["withheld"] = [e for e in r["events"] if not allowed(e)]
            rows[role][k] = row
    rows["guard"] = read("nqr-guard")["records"]
    return rows


def withheld(rows):
    text = StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(["sample", "patient", "peak_360hz", "route", "reference_100ms", "reference_150ms"])
    for role, records in rows.items():
        for k, r in sorted(records.items()):
            for e in r["withheld"]:
                w.writerow([role, k, *e[:4]])
    return text.getvalue()


if __name__ == "__main__":
    rows = audit()
    save(
        REPORT / "nqr-guard-summary.json",
        dict(sources=sources(), groups={k: summarize(r) for k, r in rows.items()}),
    )
    for name, render in (("patients", table), ("events", log), ("withheld", withheld)):
        (REPORT / f"nqr-guard-all-{name}.csv").write_text(render(rows), encoding="utf8", newline="")
