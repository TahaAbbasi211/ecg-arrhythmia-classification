"""Paired patient audit, full rematching and selective evidence sensitivity checks."""

import csv
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scripts.npr_cache import read, groups, REPORT, digest
from scripts.npr_reserve import independent, FILE
from scripts.npr_calibrate import grid, FROZEN
from scripts.npr_review import bundle
from scripts.npr_train import dataset
from scripts.pnm_report import TOLS, check_support
from scripts.avd_report import REF, aggregate
from scripts.rsn_metrics import measure
from src.npr import predict
from src.npr_features import LOCAL
from src.npr_policy import ROUTES, decide, apply
from src.research import save


def audit(item):
    k, info, a, b = item
    row = read(k)
    p, q, t, y, peaks = [row[n] for n in ("p", "q", "t", "y", "peaks")]
    np.testing.assert_equal(a, row["ref36"][: len(peaks)])
    np.testing.assert_equal(b, row["ref54"][: len(peaks)])
    _, calls = apply((p, q), peaks, info)
    matrices = {}
    active = np.flatnonzero(info["after"] != info["before"])
    for tol, ms in TOLS:
        cm = measure(p, t, y, tol, q)["cm"]
        current = cm.copy()
        for i in active:
            ref = row[f"ref{tol}"][i]
            if ref not in (4, 7):
                current[ref, info["before"][i]] -= 1
                current[ref, info["after"][i]] += 1
        if len(active):
            np.testing.assert_equal(current, measure(p, t, y, tol, calls)["cm"])
        matrices[str(ms)] = dict(previous=cm, verified=current)
    rows = []
    for i in active:
        j = info["route"][i]
        rows.append(
            [
                k,
                peaks[i],
                "NSVFX"[info["before"][i]],
                "NSVFX"[info["after"][i]],
                ROUTES[j],
                int(row["x"][i, LOCAL.index("old_v")]),
                info["transfer"][i],
                info["atrial"][i],
                info["margin"][i, j],
                REF[a[i]],
                REF[b[i]],
            ]
        )
    return k, matrices, rows


def summary(records):
    out = dict(patients=len(records))
    for _, ms in TOLS:
        key = str(ms)
        out[key] = {}
        for arm in ("previous", "verified"):
            c = np.stack([m[key][arm] for m in records.values()])
            if arm == "previous":
                old = c
            delta = c - old
            lost = -delta[:, 2, 2]
            removed = -delta[:, :, 2].sum(1) - lost
            gains = {}
            for j, name in enumerate("ns"):
                tp = delta[:, j, j]
                fp = delta[:, :, j].sum(1) - tp
                gains.update(
                    {
                        f"gained_{name}": tp.sum(),
                        f"new_{name}_fp": fp.sum(),
                        f"patients_gaining_{name}": (tp > 0).sum(),
                    }
                )
            out[key][arm] = dict(
                **aggregate(c.sum(0)),
                lost=lost.sum(),
                patients_losing_v=(lost > 0).sum(),
                removed=removed.sum(),
                helped=(removed > 0).sum(),
                without_largest=removed.sum() - removed.max(),
                **gains,
            )
    return out


def check(records, path):
    with path.open() as stream:
        for e in csv.DictReader(stream):
            if e["arm"] != "restored":
                continue
            c = records[e["patient"]][e["tolerance_ms"]]["previous"]
            j = "NSVF".index(e["class"])
            np.testing.assert_equal(
                [c[j, j], c[:, j].sum() - c[j, j], c[j].sum()],
                [int(e[n]) for n in ("tp", "fp", "references")],
            )


def slices(keys, owner, info, a, b):
    start = 0
    counts = dict(zip(*np.unique(owner, return_counts=True), strict=True))
    for k in keys:
        stop = start + counts.get(k, 0)
        if not (owner[start:stop] == k).all():
            raise ValueError("Unexpected grid order")
        yield k, {name: v[start:stop] for name, v in info.items()}, a[start:stop], b[start:stop]
        start = stop
    if start != len(owner):
        raise ValueError("Unexpected sample size")


def run():
    parts = groups() | dict(held=independent())
    if len(set().union(*parts.values())) != sum(map(len, parts.values())):
        raise ValueError("Overlapping samples")
    bank, models, limits = bundle()
    records, results = {}, {}
    changes, patients = [], []
    with ProcessPoolExecutor(4) as pool:
        for role, keys in parts.items():
            if role == "held":
                x, a, b, owner = dataset(keys, bank)
                z = predict(x, models)
            else:
                x, a, b, owner, z = grid(role)
            info = decide(x, z, limits)
            rows = {}
            for k, cm, events in pool.map(audit, slices(keys, owner, info, a, b), chunksize=6):
                rows[k] = cm
                changes.extend([[role, *e] for e in events])
                for ms, arms in cm.items():
                    for arm, c in arms.items():
                        for j, n in enumerate("NSVF"):
                            patients.append(
                                [role, k, ms, arm, n, c[j].sum(), c[j, j], c[:, j].sum() - c[j, j]]
                            )
            records.update(rows)
            results[role] = summary(rows)
            for name in ("full", "no_transfer", "no_atrial"):
                subset = info if name == "full" else decide(x, z, limits, boost=name)
                old, new = subset["before"], subset["after"]
                results[role][name] = dict(
                    removed=((old == 2) & (new != 2) & np.isin(a, [0, 1, 3, 5])).sum(),
                    lost=((old == 2) & (new != 2) & (a == 2)).sum(),
                    x_to_n=((old == 4) & (new == 0) & (a == 0)).sum(),
                    x_to_s=((old == 4) & (new == 1) & (a == 1)).sum(),
                    unscored=((old != new) & np.isin(a, [4, 7])).sum(),
                )
            m = results[role]["100"]["verified"]
            print(
                role,
                {
                    n: int(m[n])
                    for n in (
                        "removed",
                        "helped",
                        "gained_n",
                        "new_n_fp",
                        "gained_s",
                        "new_s_fp",
                        "lost",
                    )
                },
                flush=True,
            )
    check_support(records, parts["held"], FILE)
    files = [
        FROZEN,
        FILE,
        Path("scripts/npr_report.py"),
        Path("scripts/npr_review.py"),
        Path("scripts/rsn_metrics.py"),
    ]
    for prefix in ("pnm", "pnm-confirmation"):
        path = REPORT / f"{prefix}-patients.csv"
        check(records, path)
        files.append(path)
    for tag, header, rows in (
        ("patients", "sample patient tolerance_ms arm class references tp fp", patients),
        (
            "changes",
            "sample patient peak_360hz before after route prior_v transfer atrial margin ref100 ref150",
            changes,
        ),
    ):
        path = REPORT / f"npr-{tag}.csv"
        files.append(path)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(rows)
    save(
        REPORT / "npr-results.json",
        dict(sources={p.as_posix(): digest(p) for p in files}, groups=results),
    )


if __name__ == "__main__":
    run()
