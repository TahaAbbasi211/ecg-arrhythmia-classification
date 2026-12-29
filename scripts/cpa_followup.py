"""Audit the optional agreement rule and account for detector coverage in every new record."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scripts.cpa_report import settings, cohorts, population, cache, group
from scripts.cpa_repeat import items, manifest, FILE
from scripts.cpa_data import manifest as prior_manifest
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.pv_report import performance
from scripts.svc_report import summarize, TOLERANCES
from scripts.verify_assets import digest
from src.cpa_followup import evaluate
from src.research import REPORT, save


@lru_cache(None)
def original():
    return read("cpa-records")


def record(item):
    d, k = item
    with np.load(cache(*item)) as f:
        row = dict(f)
    prior, idx, keep = row["prior"], row["idx"], row["keep"]
    policies, s = evaluate(row, group(item), settings()[0])
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        result = dict(
            before=before,
            candidates=len(idx),
            candidate_s=int((row["y"][idx] == 1).sum()),
            outliers=int((s["ood"] > 1).sum()),
        )
        for name, calls in policies.items():
            delta = measured[name] - measured["parent"]
            changed = calls != prior
            if (
                (delta < 0).any()
                or delta[:, 0].any()
                or (changed & (~keep | (prior != 2) | (calls != 1))).any()
            ):
                raise ValueError("Invalid change")
            result[name] = delta[:, 1]
            result[name + "_outside"] = int(changed.sum() - delta.sum())
        if item not in items():
            saved = original()[d][k][t]
            np.testing.assert_array_equal(before, saved["before"])
            np.testing.assert_array_equal(result["original"], saved["full"])
            if saved.get("full_outside", 0) != result["original_outside"]:
                raise ValueError("Outside counts changed")
        out[t] = result
    signals = {}
    if d == "icentia":
        signals = dict(
            detections=len(row["p"]),
            kept=int(keep.sum()),
            references=len(row["labels"]),
            matches=int((row["y"][keep] != 5).sum()),
        )
    return item, out, signals


def aggregate(rows, subset, t):
    pooled = {}
    for item in subset:
        dest = pooled.setdefault(group(item), {})
        for k, v in rows[item][t].items():
            dest[k] = dest.get(k, 0) + np.asarray(v)
    before = np.stack([r["before"] for r in pooled.values()])
    out = dict(
        subjects=len(pooled),
        before=dict(**performance(before), s_as_v=int(before[:, 1, 2].sum())),
        with_errors=int((before[:, 1, 2] > 0).sum()),
    )
    if t == "36":
        for name in ("candidates", "candidate_s", "outliers"):
            out[name] = sum(int(r[name]) for r in pooled.values())
    for name in ("original", "full"):
        stats = summarize(pooled, name)
        stats["window_regressions"] = summarize({i: rows[i][t] for i in subset}, name)["regressions"]
        out[name] = stats
    return out


def subsets():
    old = prior_manifest()
    new = manifest()
    if set(old) & set(new) or len({r["hashes"]["dat"] for r in {**old, **new}.values()}) != len(
        old
    ) + len(new):
        raise ValueError("Overlapping samples")
    return dict(
        cohorts(),
        confirmation=items(),
        **{"confirmation_" + s: [i for i in items() if new[i[1]]["stratum"] == s] for s in ("S", "V")},
    )


def report(rows):
    if set(rows) != set(population() + items()):
        raise ValueError("Incomplete paired replay")
    return {k: {t: aggregate(rows, v, t) for t in TOLERANCES} for k, v in subsets().items()}


if __name__ == "__main__":
    rows = {}
    coverage = {}
    with ProcessPoolExecutor(4) as pool:
        for item, recording, counts in pool.map(record, population() + items(), chunksize=12):
            rows[item] = recording
            if counts:
                coverage[item[1]] = counts
    groups = report(rows)
    sources = [
        FILE,
        REPORT / "cpa-summary.json",
        Path("scripts/cpa_repeat.py"),
        Path("src/cpa_followup.py"),
        Path("scripts/cpa_followup.py"),
    ]
    save(
        REPORT / "cpa-followup.json",
        dict(
            groups=groups,
            coverage=coverage,
            confirmation={k: rows[d, k] for d, k in items()},
            changes={
                "/".join(i): {t: r[t]["full"] - r[t]["original"] for t in TOLERANCES}
                for i, r in rows.items()
                if any(not np.array_equal(r[t]["full"], r[t]["original"]) for t in TOLERANCES)
            },
            sources={path.as_posix(): digest(path) for path in sources},
        ),
    )
    for k, v in groups.items():
        a = v["36"]
        print(k, a["before"]["s_as_v"], a["full"]["moves"], a["full"]["helped"], a["full"]["wrong"])
