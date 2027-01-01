"""Audit all baseline V misses and independently rematch each changed timeline."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import json
import numpy as np
from scripts.lqr_cache import read, groups, independent, digest, REPORT
from scripts.lqr_review import bundle, features, LABELS, ROUTES, recover, FROZEN
from scripts.avd_report import REF, aggregate
from scripts.rsn_metrics import match_peaks_1to1, measure
from src.research import save

ARMS = ("previous", "local", "transfer", "combined")
TOLS = ((36, 100), (54, 150))


def audit(item):
    role, k = item
    row = read(k)
    p, q, t, y = [row[n] for n in ("p", "q", "t", "y")]
    modes, _ = bundle()
    peaks, x = features(row["peaks"], row["x"], row["d"], k)
    keep = row["x"][:, 0] != 2
    grids = {"previous": (p, q)}
    changes = []
    for arm, policy in (modes | {"combined": modes}).items():
        grids[arm], info = recover((p, q), peaks, x, policy)
        for i in np.flatnonzero(info["active"]):
            changes.append(
                [
                    role,
                    k,
                    arm,
                    int(peaks[i]),
                    LABELS[int(x[i, 0])],
                    ROUTES[info["route"][i]],
                    float(x[i, 3]),
                    float(info["base"][i]),
                    float(info["cross"][i]),
                    float(info["margin"][i]),
                    REF[row["ref36"][keep][i]],
                    REF[row["ref54"][keep][i]],
                ]
            )
    matrices = {}
    misses = []
    for tol, ms in TOLS:
        cm = {}
        matched = {}
        for arm, (a, b) in grids.items():
            same = arm != "previous" and np.array_equal(a, p) and np.array_equal(b, q)
            cm[arm] = cm["previous"] if same else measure(a, t, y, tol, b)["cm"]
            if role != "training":
                if same:
                    matched[arm] = matched["previous"]
                else:
                    label = np.full(len(y), 5, int)
                    for i, j in match_peaks_1to1(t, a, tolerance=tol):
                        label[j] = b[i]
                    matched[arm] = label
        matrices[str(ms)] = cm
        if role != "training":
            for j in np.flatnonzero((y == 2) & (matched["previous"] != 2)):
                misses.append([role, k, ms, int(t[j]), *(LABELS[matched[arm][j]] for arm in ARMS)])
    return k, matrices, changes, misses


def stats(records):
    out = dict(patients=len(records))
    for _, ms in TOLS:
        key = str(ms)
        out[key] = {}
        for arm in ARMS:
            c = np.stack([m[key][arm] for m in records.values()])
            if arm == "previous":
                old = c
            delta = c - old
            gain = delta[:, 2, 2]
            fp = delta[:, :, 2].sum(1) - gain
            out[key][arm] = dict(
                **aggregate(c.sum(0)),
                helped=(gain > 0).sum(),
                harmed=(gain < 0).sum(),
                more_fp=(fp > 0).sum(),
                gain=gain.sum(),
                gain_without_largest=gain.sum() - gain.max(),
                fewer_correct={n: int((delta[:, i, i] < 0).sum()) for i, n in enumerate("NSVF")},
            )
    return out


def check(records):
    for stem in ("avd", "avd-confirmation"):
        with (REPORT / f"{stem}-patients.csv").open() as stream:
            for e in csv.DictReader(stream):
                if e["arm"] != "expanded" or e["patient"] == "p04558":
                    continue
                cm = records[e["patient"]][e["tolerance_ms"]]["previous"]
                j = "NSVF".index(e["class"])
                np.testing.assert_equal(
                    [cm[j, j], cm[:, j].sum() - cm[j, j], cm[j].sum()],
                    [int(e[n]) for n in ("tp", "fp", "references")],
                )
    data, counts = {}, {}
    for name in ("avd", "avd-confirmation", "lqr"):
        data = json.loads(Path(f"configs/{name}.json").read_text())
        counts.update(data["counts"])
    for k, r in independent().items():
        c = counts[r["segment"]]
        for ms in ("100", "150"):
            np.testing.assert_equal(records[k][ms]["previous"].sum(1)[:3], [c[n] for n in "NSV"])


def run():
    parts = groups() | dict(independent=independent())
    if len(set().union(*parts.values())) != sum(map(len, parts.values())):
        raise ValueError("Overlapping samples")
    records, results = {}, {}
    changes, misses, patients = [], [], []
    with ProcessPoolExecutor(4) as pool:
        for role, keys in parts.items():
            rows = {}
            for k, cm, events, errors in pool.map(audit, [(role, k) for k in keys], chunksize=4):
                rows[k] = cm
                changes.extend(events)
                misses.extend(errors)
                for ms, arms in cm.items():
                    for arm, c in arms.items():
                        for j, n in enumerate("NSVF"):
                            patients.append(
                                [role, k, ms, arm, n, c[j].sum(), c[j, j], c[:, j].sum() - c[j, j]]
                            )
            records.update(rows)
            results[role] = stats(rows)
            print(
                role,
                {
                    a: (d["gain"], d["helped"], d["false_positive"])
                    for a, d in results[role]["100"].items()
                },
                flush=True,
            )
    check(records)
    files = [
        FROZEN,
        Path("scripts/lqr_report.py"),
        Path("scripts/lqr_review.py"),
        Path("scripts/rsn_metrics.py"),
        REPORT / "avd-patients.csv",
        REPORT / "avd-confirmation-patients.csv",
    ]
    for tag, header, rows in (
        ("patients", "sample patient tolerance_ms arm class references tp fp", patients),
        (
            "misses",
            "sample patient tolerance_ms reference_360hz previous local transfer combined",
            misses,
        ),
        (
            "changes",
            "sample patient arm peak_360hz previous route gain_ratio local cross margin ref100 ref150",
            changes,
        ),
    ):
        path = REPORT / f"lqr-{tag}.csv"
        files.append(path)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(rows)
    save(
        REPORT / "lqr-results.json",
        dict(sources={p.as_posix(): digest(p) for p in files}, groups=results),
    )


if __name__ == "__main__":
    run()
