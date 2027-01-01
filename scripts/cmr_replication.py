"""Compare both initial arms and supplemental routes without pooling successive samples."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
from io import StringIO
import numpy as np
from scripts.cmr_extension import groups, sources
from scripts.cmr_report import evaluate, summary, measure, read, cached, table, initial, HEADER
from scripts.verify_assets import digest
from src.cmr_extension import extend, EXTRA
from src.cmr_strict import strict
from src.research import REPORT, save


def update(row, d, out):
    active = out[d["pred"] == 1] == 2
    revised = dict(row, changes=d["peaks"][active])
    if not active.any():
        return row
    for t in ("36", "54"):
        before = row[t]["previous"]
        cm = measure(d["p"], d["t"], d["y"], int(t), out)["cm"]
        counts = np.bincount(d["ref" + t][active], minlength=6)
        delta = counts.copy()
        delta[4] = 0
        check = np.array(before["cm"])
        check[:, 1] -= delta
        check[:, 2] += delta
        np.testing.assert_equal(check, cm)
        revised[t] = dict(
            previous=before, adaptive=dict(cm=cm, calls=[(out == c).sum() for c in (1, 2)])
        )
        revised["audit" + t] = dict(row["audit" + t], accepted=counts)
    return revised


def compare(job):
    role, k, prior, cfg, extra = job
    raw = ""
    if prior is None:
        prior, raw = evaluate((role, k, None, cfg))
    d = cached(k)
    inputs = ((d["p"], d["pred"]), d["peaks"], d["x"], d["ok"], cfg)
    (_, out), info = extend(*inputs, extra)
    events = [
        [
            role,
            k,
            int(d["peaks"][i]),
            *["NSVFQU"[d["ref" + t][i]] for t in ("36", "54")],
            EXTRA[info["route"][i]],
            info["margin"][i],
            info["confidence"][i],
        ]
        for i in np.flatnonzero(info["active"])
    ]
    revised = update(prior, d, out) if events else prior
    if not set(prior["changes"]).issubset(revised["changes"]) or len(revised["changes"]) != len(
        prior["changes"]
    ) + len(events):
        raise ValueError("Invalid extension")
    buffered = None
    if role == "replication":
        (_, out), _ = strict(*inputs)
        buffered = update(prior, d, out) if len(prior["changes"]) else prior
    return revised, events, prior, buffered, raw


def run():
    past, fresh = groups()
    cfg = read("cmr-frozen")
    extra = read("cmr-extension")
    if extra["sources"] != sources():
        raise ValueError("Changed extension")
    records = read("cmr-results")["records"]
    if {k for g in records.values() for k in g} != set(past):
        raise ValueError("Missing previous cohort")
    extension = {}
    original = {}
    conservative = {}
    events = StringIO()
    w = csv.writer(events, lineterminator="\n")
    w.writerow(
        [
            "sample",
            "patient",
            "peak_360hz",
            "reference_100ms",
            "reference_150ms",
            "route",
            "margin",
            "confidence",
        ]
    )
    lines = [",".join(HEADER) + "\n"]
    counts = initial()["counts"]
    with ProcessPoolExecutor(4) as pool:
        for role, patients in dict(records, replication=dict.fromkeys(fresh)).items():
            jobs = [(role, k, r, cfg, extra) for k, r in patients.items()]
            rows = {}
            for k, (row, added, base, buffered, ledger) in zip(
                patients, pool.map(compare, jobs), strict=True
            ):
                rows[k] = row
                w.writerows(added)
                if role == "replication":
                    lines.append(ledger)
                    for t in ("36", "54"):
                        np.testing.assert_equal(
                            base[t]["previous"]["cm"].sum(1)[:3], [counts[k][c] for c in "NSV"]
                        )
                    original[k] = base
                    conservative[k] = buffered
            print(role, len(rows), flush=True)
            extension[role] = rows
    files = [
        Path("scripts/cmr_replication.py"),
        Path("src/cmr_strict.py"),
        REPORT / "cmr-extension.json",
    ]
    save(
        REPORT / "cmr-replication.json",
        dict(
            sources={f.as_posix(): digest(f) for f in files},
            records=extension["replication"],
            groups={n: summary(g) for n, g in extension.items()},
            original=summary(original),
            conservative=summary(conservative),
        ),
    )
    (REPORT / "cmr-replication-events.csv").write_text("".join(lines), encoding="utf8", newline="")
    (REPORT / "cmr-added.csv").write_text(events.getvalue(), encoding="utf8", newline="")
    (REPORT / "cmr-extended-patients.csv").write_text(table(extension), encoding="utf8", newline="")


if __name__ == "__main__":
    run()
