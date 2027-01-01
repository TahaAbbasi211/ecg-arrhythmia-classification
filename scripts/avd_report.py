"""Audit stage-by-stage performance, all suppressed calls and every baseline missed V."""

import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scripts.avd_review import models, verify, LABELS, ROUTES
from scripts.avd_cache import load, targets, development, held, read, REPORT, digest
from scripts.avd_calibrate import inputs, scores
from scripts.avd_reserve import FILE
from scripts.rsn_metrics import match_peaks_1to1, measure, summary
from src.research import save

ARMS = ("previous", "initial", "screened", "verified", "expanded")
REF = ("N", "S", "V", "F", "Q", "extra", "review", "outside")
CHANGE = "sample patient peak_360hz before after route logit margin ref100 ref150 protected".split()
MISS = "sample patient tolerance_ms reference_360hz previous candidate final".split()


@lru_cache(None)
def bundle():
    return models(), digest(REPORT / "avd-trees.json")


def stages(before, types, ref, active, protected):
    """Update only the changed columns. Recheck against full rematching below."""
    matrices = {"previous": before}
    for arm, mask in zip(
        ARMS[1:], (active | protected, active & (types == 2), active & (types != 5), active), strict=True
    ):
        cm = before.copy()
        for i in np.flatnonzero(mask):
            j = ref[i]
            if j in (4, 7):
                continue
            old = types[i]
            if old != 5 or j != 5:
                cm[j, old] -= 1
            cm[j, 4 if old == 2 else 2] += 1
        if (cm < 0).any():
            raise ValueError("Inconsistent event ledger")
        matrices[arm] = cm
    return matrices


def audit(item):
    role, k = item
    d = load(k)
    p, q, t, y, peaks, types, x = [d[n] for n in ("p", "q", "t", "y", "peaks", "types", "x")]
    cfg, version = bundle()
    cached = scores(k, version) if role in ("training", "target") else None
    (out, calls), info = verify((p, q), peaks, types, x, cfg, cached)
    active = info["active"]
    changes = [
        [
            role,
            k,
            int(peaks[i]),
            LABELS[types[i]],
            LABELS[4 if types[i] == 2 and active[i] else 2],
            ROUTES[info["route"][i]],
            float(info["score"][i]),
            float(info["margin"][i]),
            REF[d["ref36"][i]],
            REF[d["ref54"][i]],
            int(info["protected"][i]),
        ]
        for i in np.flatnonzero(active | info["protected"])
    ]
    result = dict(changes=changes, misses=[], candidates=np.bincount(types, minlength=7))
    for tol in (36, 54):
        before = measure(p, t, y, tol, q)["cm"]
        arms = stages(before, types, d[f"ref{tol}"], active, info["protected"])
        if active.any() or role != "training":
            np.testing.assert_equal(arms["expanded"], measure(out, t, y, tol, calls)["cm"])
        result[str(tol)] = arms
        if role == "training":
            continue

        def matches(times):
            result = np.full(len(t), -1, int)
            for i, j in match_peaks_1to1(t, times, tolerance=tol):
                result[j] = i
            return result

        old, new = matches(p), matches(out)
        allp = np.sort(np.r_[p, peaks[types == 5]])
        allidx = matches(allp)
        pool = set(peaks)
        for j in np.flatnonzero(y == 2):
            prior = q[old[j]] if old[j] >= 0 else 5
            final = calls[new[j]] if new[j] >= 0 else 5
            candidate = allidx[j] >= 0 and allp[allidx[j]] in pool
            if prior != 2 or final != 2:
                result["misses"].append(
                    [
                        role,
                        k,
                        100 if tol == 36 else 150,
                        int(t[j]),
                        LABELS[prior],
                        int(candidate),
                        LABELS[final],
                    ]
                )
    return k, result


def aggregate(cm):
    return dict(
        cm=cm, **summary(cm), correct=int(cm[2, 2]), false_positive=int(cm[:, 2].sum() - cm[2, 2])
    )


def report(rows):
    out = dict(
        patients=len(rows),
        candidates=np.sum([r["candidates"] for r in rows.values()], axis=0),
        changes=sum(1 - e[-1] for r in rows.values() for e in r["changes"]),
        protected=sum(e[-1] for r in rows.values() for e in r["changes"]),
    )
    for t in ("36", "54"):
        out[t] = {}
        for arm in ARMS:
            cm = np.stack([r[t][arm] for r in rows.values()])
            out[t][arm] = aggregate(cm.sum(0))
            if arm == "previous":
                old = cm
            gain = cm[:, 2, 2] - old[:, 2, 2]
            removed = old[:, :, 2].sum(1) - cm[:, :, 2].sum(1) + gain
            ref = 8 if t == "36" else 9
            lost = sum(
                1
                for r in rows.values()
                for e in r["changes"]
                if e[ref] == "V"
                and e[3] == "V"
                and arm != "previous"
                and (arm == "initial" or not e[-1])
            )
            out[t][arm].update(
                helped=(gain > 0).sum(),
                harmed=(gain < 0).sum(),
                fewer_fp=(removed > 0).sum(),
                more_fp=(removed < 0).sum(),
                fp_reduction_without_largest=removed.sum() - removed.max(),
                net_gain=gain.sum(),
                recovered=gain.sum() + lost,
                lost=lost,
            )
    return out


def check(records):
    old = records["training"] | records["target"]
    for prefix in ("cld", "cld-second"):
        with (REPORT / f"{prefix}-patients.csv").open() as stream:
            for e in csv.DictReader(stream):
                t = "36" if e["tolerance_ms"] == "100" else "54"
                cm = old[e["patient"]][t]["previous"]
                i = "NSV".index(e["class"])
                np.testing.assert_equal(
                    [cm[i, i], cm[:, i].sum() - cm[i, i], cm[i].sum()],
                    [int(e[n]) for n in ("adaptive_tp", "adaptive_fp", "references")],
                )
    data = json.loads(FILE.read_text())
    for k, row in records["held"].items():
        c = data["counts"][data["records"][k]["segment"]]
        for t in ("36", "54"):
            np.testing.assert_equal(row[t]["previous"].sum(1)[:3], [c[n] for n in "NSV"])


def run(confirm=False):
    model = read("avd-frozen")
    if model["sources"] != inputs():
        raise ValueError("Changed experiment")
    prefix = "avd"
    if confirm:
        from scripts.avd_confirm_data import confirmation

        groups = dict(confirmation=confirmation())
        prefix = "avd-confirmation"
    else:
        groups = dict(held=held(), target=targets(), training=development())
    if len(set().union(*groups.values())) != sum(map(len, groups.values())):
        raise ValueError("Patient overlap")
    records = {}
    with ProcessPoolExecutor(4) as pool:
        for role, keys in groups.items():
            rows = dict(pool.map(audit, [(role, k) for k in keys], chunksize=4))
            records[role] = rows
            g = report(rows)
            print(
                role,
                len(keys),
                g["changes"],
                [(m, g["36"][m]["correct"], g["36"][m]["false_positive"]) for m in ARMS],
                flush=True,
            )
    if confirm:
        from scripts.avd_confirm_data import FILE as extra

        data = json.loads(extra.read_text())
        counts = json.loads(FILE.read_text())["counts"] | data["counts"]
        for k, r in records["confirmation"].items():
            c = counts[data["records"][k]["segment"]]
            for t in ("36", "54"):
                np.testing.assert_equal(r[t]["previous"].sum(1)[:3], [c[n] for n in "NSV"])
    else:
        check(records)
    files = [
        Path(f"scripts/{n}.py")
        for n in ("avd_report", "avd_review", "rsn_metrics", "evaluate_ds2", "qv_freeze")
    ]
    files.extend(REPORT / n for n in ("avd-frozen.json", "cld-patients.csv", "cld-second-patients.csv"))
    if confirm:
        files.extend([extra, Path("scripts/avd_confirm_data.py"), REPORT / "avd-results.json"])
    for name, header in (
        ("changes", CHANGE),
        ("misses", MISS),
        ("patients", "sample patient tolerance_ms arm class references tp fp".split()),
    ):
        path = REPORT / f"{prefix}-{name}.csv"
        files.append(path)
        with path.open("w", encoding="utf-8", newline="") as stream:
            w = csv.writer(stream, lineterminator="\n")
            w.writerow(header)
            for role, rows in records.items():
                for k, r in rows.items():
                    if name != "patients":
                        w.writerows(r[name])
                        continue
                    for t, ms in (("36", 100), ("54", 150)):
                        for arm, cm in r[t].items():
                            for j, n in enumerate("NSVF"):
                                w.writerow(
                                    [
                                        role,
                                        k,
                                        ms,
                                        arm,
                                        n,
                                        cm[j].sum(),
                                        cm[j, j],
                                        cm[:, j].sum() - cm[j, j],
                                    ]
                                )
    save(
        REPORT / f"{prefix}-results.json",
        dict(
            sources={p.as_posix(): digest(p) for p in files},
            groups={role: report(rows) for role, rows in records.items()},
        ),
    )


if __name__ == "__main__":
    run()
