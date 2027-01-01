"""Paired patient bootstrap and X recovery counts on the independent sample."""

import csv
from collections import Counter
from pathlib import Path
import json
from scripts.pnm_sensitivity import paired, REPORT, save, digest


def run():
    path = REPORT / "npr-patients.csv"
    events = REPORT / "npr-changes.csv"
    result = REPORT / "npr-results.json"
    held = json.loads(result.read_text())["groups"]["held"]
    with path.open() as stream:
        counts = {
            (e["patient"], e["tolerance_ms"], e["arm"]): [int(e[k]) for k in ("tp", "fp", "references")]
            for e in csv.DictReader(stream)
            if e["class"] == "V" and e["sample"] == "held"
        }
    with events.open() as stream:
        changes = [r for r in csv.DictReader(stream) if r["sample"] == "held" and r["before"] == "X"]
    patients = sorted({k for k, _, _ in counts})
    estimates = {}
    for ms in ("100", "150"):
        rows = []
        for k in patients:
            old, new = [counts[k, ms, arm] for arm in ("previous", "verified")]
            if old[2] != new[2]:
                raise ValueError("Reference support changed")
            rows.append(old[:2] + new)
        estimates[ms] = paired(rows)
        for j, c in enumerate("NS"):
            scored = [r for r in changes if r["after"] == r["ref" + ms] == c]
            by_patient = Counter(r["patient"] for r in scored)
            estimates[ms]["x_to_" + c.lower()] = dict(
                available=held[ms]["previous"]["cm"][j][4],
                correct=len(scored),
                from_prior_v=sum(r["prior_v"] == "1" for r in scored),
                patients=len(by_patient),
                without_largest=len(scored) - max(by_patient.values(), default=0),
            )
    files = [
        path,
        events,
        result,
        Path("scripts/npr_sensitivity.py"),
        Path("scripts/pnm_sensitivity.py"),
    ]
    save(
        REPORT / "npr-sensitivity.json",
        dict(sources={p.as_posix(): digest(p) for p in files}, groups=estimates, seed=42, draws=20000),
    )


if __name__ == "__main__":
    run()
