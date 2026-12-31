"""Audit each patient, including false S missed by the candidate gates."""

import csv
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.acp_cache import cache
from scripts.dro_report import read
from scripts.lpr_audit import labels
from scripts.rsn_metrics import measure, reference
from scripts.verify_assets import digest
from src.ace import policy
from src.ace_guard import perturb
from src.research import REPORT, save


def check(k, archived, frozen):
    with np.load(cache(k)) as data:
        grids, d = policy(dict(data), frozen)
    p, pred = grids["previous"]
    t, y = reference(k)
    ix = np.flatnonzero(pred == 1)
    margins = perturb(d, frozen)
    out = {}
    for tol in (36, 54):
        for name in ("previous", "adaptive"):
            q, calls = grids[name]
            np.testing.assert_equal(measure(q, t, y, tol, calls)["cm"], archived[str(tol)][name]["cm"])
        truth = labels(p, t, y, tol)[ix]

        def counts(mask):
            return np.bincount(truth[mask], minlength=6)

        out[str(tol)] = dict(
            all=counts(np.ones(len(ix), bool)),
            earlier=counts(d["eligible"]),
            current=counts(d["expanded"]),
            new=counts(d["expanded"] & ~d["eligible"]),
            corrected=counts(d["correct"]),
            stable=counts(d["correct"] & (margins > 0).all(0)),
            drop_one=[counts(mask) for mask in margins > 0],
            strict_drop_one=[counts(mask) for mask in margins > 0.025],
        )
    return out


def sources():
    paths = [Path("scripts/ace_audit.py"), REPORT / "ace-results.json", REPORT / "ace-frozen.json"]
    return {p.as_posix(): digest(p) for p in paths}


def corrections(rows):
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "sample",
            "patient",
            "tolerance_ms",
            "previous_candidates",
            "current_candidates",
            "new_candidates",
            "correct_N",
            "lost_S",
            "other_scored",
            "unscored",
            "N_references",
            "N_previous_tp",
            "N_current_tp",
        ]
    )
    for role, records in rows.items():
        for k, r in sorted(records.items()):
            for j, t in enumerate(("36", "54"), 2):
                before, after = [np.asarray(r[t][f]["cm"]) for f in ("previous", "adaptive")]
                counts = np.bincount(["NSVFQU".index(event[j]) for event in r["events"]], minlength=6)
                writer.writerow(
                    [
                        role,
                        k,
                        int(t) * 1000 // 360,
                        r["eligible"],
                        r["expanded"],
                        r["newly_eligible"],
                        counts[0],
                        counts[1],
                        counts[[2, 3, 5]].sum(),
                        counts[4],
                        before[0].sum(),
                        before[0, 0],
                        after[0, 0],
                    ]
                )
    return stream.getvalue()


if __name__ == "__main__":
    rows = read("ace-results")["records"]
    (REPORT / "ace-corrections.csv").write_text(corrections(rows), encoding="utf8", newline="")
    frozen = read("ace-frozen")
    changed = {k: r for k, r in rows["development"].items() if r["expanded"] or r["eligible"]}
    save(
        REPORT / "ace-audit.json",
        dict(
            sources=sources(),
            records={k: check(k, r, frozen) for k, r in (changed | rows["held"]).items()},
        ),
    )
