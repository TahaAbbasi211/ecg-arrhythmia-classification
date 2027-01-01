"""Audit per-patient effects, including true V losses and unscored Q/outside changes."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.pnm_cache import load, split, held, REPORT, digest
from scripts.pnm_reserve import PATH
from scripts.pnm_confirm_data import FILE, confirmation
from scripts.pnm_review import FROZEN, verify, apply, ROUTES
from scripts.avd_report import REF, aggregate
from scripts.rsn_metrics import measure
from src.research import save

ARMS = ("previous", "screened", "initial", "restored")
TOLS = ((36, 100), (54, 150))


def audit(item):
    role, k = item
    row = load(k)
    p, q, t, y, peaks, x = [row[n] for n in ("p", "q", "t", "y", "peaks", "x")]
    grid = p, q
    (_, after), info = verify(grid, peaks, x)
    active = info["active"]
    _, screen = apply(grid, peaks, info, restore=False)
    _, initial = apply(grid, peaks, dict(info, restore=info["initial"]))
    assert np.array_equal(after != q, screen != q)
    rows = []
    for i in np.flatnonzero(active):
        rows.append(
            [
                role,
                k,
                int(peaks[i]),
                "N" if info["initial"][i] else "X",
                "N" if info["restore"][i] else "X",
                ROUTES[info["route"][i]],
                *map(float, info["z"][i]),
                float(info["reject_margin"][i]),
                float(info["normal_margin"][i]),
                REF[row["ref36"][i]],
                REF[row["ref54"][i]],
            ]
        )
    matrices = {}
    for tol, ms in TOLS:
        cm = measure(p, t, y, tol, q)["cm"]
        arms = {"previous": cm}
        for arm, calls in (("screened", screen), ("initial", initial), ("restored", after)):
            current = cm.copy()
            for i in np.flatnonzero(active):
                ref = row[f"ref{tol}"][i]
                if ref not in (4, 7):
                    current[ref, 2] -= 1
                    current[ref, calls[np.searchsorted(p, peaks[i])]] += 1
            if (current < 0).any():
                raise ValueError("Invalid change ledger")
            if active.any() and (arm == "restored" or role in ("target", "held", "confirmation")):
                np.testing.assert_equal(current, measure(p, t, y, tol, calls)["cm"])
            arms[arm] = current
        matrices[str(ms)] = arms
    return k, matrices, rows


def summary(records):
    out = dict(patients=len(records))
    for _, ms in TOLS:
        key = str(ms)
        out[key] = {}
        for arm in ARMS:
            c = np.stack([m[key][arm] for m in records.values()])
            if arm == "previous":
                old = c
            delta = c - old
            lost = -delta[:, 2, 2]
            removed = -delta[:, :, 2].sum(1) - lost
            out[key][arm] = dict(
                **aggregate(c.sum(0)),
                lost=lost.sum(),
                patients_losing_v=(lost > 0).sum(),
                removed=removed.sum(),
                helped=(removed > 0).sum(),
                without_largest=removed.sum() - removed.max(),
                gained_n=delta[:, 0, 0].sum(),
                new_n_fp=delta[:, :, 0].sum() - delta[:, 0, 0].sum(),
            )
    return out


def check(records, independent):
    with (REPORT / "lqr-patients.csv").open() as stream:
        for e in csv.DictReader(stream):
            if e["arm"] != "combined":
                continue
            c = records[e["patient"]][e["tolerance_ms"]]["previous"]
            j = "NSVF".index(e["class"])
            np.testing.assert_equal(
                [c[j, j], c[:, j].sum() - c[j, j], c[j].sum()],
                [int(e[n]) for n in ("tp", "fp", "references")],
            )
    replication = json.loads((REPORT / "lqr-replication.json").read_text())
    for k, data in replication["records"].items():
        for ms, row in data.items():
            np.testing.assert_equal(records[k][ms]["previous"], row["combined"])
    check_support(records, independent, PATH)


def check_support(records, independent, manifest):
    counts = json.loads(manifest.read_text())["counts"]
    for k, r in independent.items():
        c = counts[r["segment"]]
        for _, ms in TOLS:
            np.testing.assert_equal(records[k][str(ms)]["previous"].sum(1)[:3], [c[n] for n in "NSV"])


def run(confirm=False):
    parts = split() | dict(held=held())
    prefix = "pnm"
    if confirm:
        extra = confirmation()
        if set(extra).intersection(set().union(*parts.values())):
            raise ValueError("Repeated confirmation patient")
        parts = dict(confirmation=extra)
        prefix = "pnm-confirmation"
    if len(set().union(*parts.values())) != sum(map(len, parts.values())):
        raise ValueError("Overlapping samples")
    records, results = {}, {}
    changes, patients = [], []
    with ProcessPoolExecutor(4) as pool:
        for role, keys in parts.items():
            rows = {}
            for k, cm, events in pool.map(audit, [(role, k) for k in keys], chunksize=6):
                rows[k] = cm
                changes.extend(events)
                for ms, arms in cm.items():
                    for arm, c in arms.items():
                        for j, n in enumerate("NSVF"):
                            patients.append(
                                [role, k, ms, arm, n, c[j].sum(), c[j, j], c[:, j].sum() - c[j, j]]
                            )
            records.update(rows)
            results[role] = summary(rows)
            m = results[role]["100"]["restored"]
            print(
                role,
                {n: int(m[n]) for n in ("removed", "helped", "gained_n", "new_n_fp", "lost")},
                flush=True,
            )
    if confirm:
        check_support(records, extra, FILE)
    else:
        check(records, parts["held"])
    files = [
        FROZEN,
        FILE,
        Path("scripts/pnm_confirm_data.py"),
        Path("scripts/pnm_report.py"),
        Path("scripts/pnm_review.py"),
        Path("scripts/rsn_metrics.py"),
        REPORT / "lqr-patients.csv",
        REPORT / "lqr-replication.json",
    ]
    for tag, header, rows in (
        ("patients", "sample patient tolerance_ms arm class references tp fp", patients),
        (
            "changes",
            "sample patient peak_360hz initial after route v_logit n_logit artifact_logit reject_margin normal_margin ref100 ref150",
            changes,
        ),
    ):
        path = REPORT / f"{prefix}-{tag}.csv"
        files.append(path)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(rows)
    save(
        REPORT / f"{prefix}-results.json",
        dict(sources={p.as_posix(): digest(p) for p in files}, groups=results),
    )


if __name__ == "__main__":
    import sys

    run("--confirmation" in sys.argv)
