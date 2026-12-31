"""Post-hoc audit of local-only proposals withheld by cross-patient retrieval."""

import csv
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.lav_cache import dataset, extract_record
from scripts.lav_report import sources as reporting
from scripts.lpr_audit import labels
from scripts.rsn_metrics import reference
from scripts.verify_assets import digest
from src.lav import policy, ROUTES
from src.lav_retrieval import retrieve
from src.research import REPORT, save


def sources():
    paths = [Path("scripts/lav_disagreement.py"), REPORT / "lav-results.json"]
    return reporting() | {p.as_posix(): digest(p) for p in paths}


def review(grid, d, frozen):
    grids, e = policy(grid, d, frozen)
    ix = grid[1] == 1
    mask = (grids["no_retrieval"][1][ix] == 2) & (grids["adaptive"][1][ix] == 1)
    return mask, e


def events(k, d, frozen):
    mask, e = review((d["peaks"], np.ones(len(d["peaks"]), int)), d, frozen)
    result = []
    for i in np.flatnonzero(mask):
        j = e["route"][i]
        score = float(e["score"][i])
        result.append(
            [
                k,
                int(d["peaks"][i]),
                ROUTES[j],
                score - e["contrast"][i],
                score,
                frozen["limits"][j],
                *["NSVFQU"[d["ref" + t][i]] for t in ("36", "54")],
            ]
        )
    return result


def render(groups):
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "sample",
            "patient",
            "peak_360hz",
            "route",
            "local_score",
            "score",
            "limit",
            "reference_100ms",
            "reference_150ms",
        ]
    )
    for split, rows in groups.items():
        for row in rows:
            writer.writerow([split, *row])
    return stream.getvalue()


def run():
    report = read("lav-results")
    if report["sources"] != reporting():
        raise ValueError("Rebuild comparison")
    frozen = read("lav-frozen")
    bank = read("lav-bank")
    d = dataset()
    d.update(retrieve(d, d["patient"], bank))
    groups = {}
    for split, rows in report["records"].items():
        log = []
        for k, r in sorted(rows.items()):
            if not r["candidates"]:
                continue
            if split == "development":
                ix = np.flatnonzero(d["patient"] == k)
                record = {key: v[ix] for key, v in d.items()}
            else:
                (p, pred), record, _ = extract_record(k)
                record.update(retrieve(record, k, bank), peaks=p[pred == 1])
                t, y = reference(k)
                for tol in (36, 54):
                    record["ref" + str(tol)] = labels(p, t, y, tol)[pred == 1]
            log.extend(events(k, record, frozen))
        groups[split] = log
    save(REPORT / "lav-disagreement.json", dict(sources=sources(), groups=groups))
    (REPORT / "lav-disagreement.csv").write_text(render(groups), encoding="utf8", newline="")


if __name__ == "__main__":
    run()
