"""Preserve original outcomes and separately replay the high-agreement sensitivity analysis."""

from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.rbf_report import settings, previous_settings, cohorts, population, group, cache
from scripts.rbf_single import items, FILE
from scripts.dro_report import read
from scripts.svc_report import summarize, TOLERANCES
from scripts.br_report import measure, apply_moves
from scripts.verify_assets import digest
from src.rbf import residual
from src.rbf_followup import followup
from src.research import REPORT, save


@lru_cache(None)
def original():
    return read("rbf-records")


def record(item):
    d, k = item
    with np.load(cache(*item)) as f:
        row = dict(f)
    a = residual(row, previous_settings()[0])
    primary, calls, s = followup(a, group(item), settings()[0])
    out = {}
    for t in TOLERANCES:
        cm = measure(row, a["keep"], dict(parent=a["prior"], primary=primary, extended=calls), int(t))
        before = apply_moves(cm["before"], cm["parent"])
        result = dict(before=before)
        for key, pred in (("primary", primary), ("extended", calls)):
            delta = cm[key] - cm["parent"]
            changed = pred != a["prior"]
            if (
                delta[:, 0].any()
                or (delta < 0).any()
                or (changed & (~a["keep"] | (pred != 1) | (a["prior"] != 2))).any()
            ):
                raise ValueError("Invalid change")
            result[key] = delta[:, 1]
            result[key + "_outside"] = int(changed.sum() - delta.sum())
        if item not in items():
            prior = original()[d][k][t]
            np.testing.assert_array_equal(result["before"], prior["before"])
            np.testing.assert_array_equal(result["primary"], prior["full"])
            if result["primary_outside"] != prior.get("full_outside", 0):
                raise ValueError("Mismatch outside the annotated region")
        out[t] = result
    ids = a["idx"][s["extra"]]
    return (
        item,
        out,
        dict(
            peaks=row["p"][ids],
            reference=row["y"][ids],
            saving=s["benefit"][s["extra"]],
            limit=s["limit"][s["extra"]],
        ),
    )


def aggregate(rows, subset, t):
    pooled = {}
    for item in subset:
        dest = pooled.setdefault(group(item), {})
        for k, v in rows[item][t].items():
            dest[k] = dest.get(k, 0) + np.asarray(v)
    return dict(
        subjects=len(pooled),
        before=sum(int(v["before"][1, 2]) for v in pooled.values()),
        **{name: summarize(pooled, name) for name in ("primary", "extended")},
        beneficiaries={k: int(v["extended"][1]) for k, v in pooled.items() if v["extended"][1]},
    )


if __name__ == "__main__":
    rows = {}
    extras = {}
    with ProcessPoolExecutor(4) as pool:
        for item, row, details in pool.map(record, population() + items(), chunksize=12):
            rows[item] = row
            if len(details["peaks"]):
                extras["/".join(item)] = details
    groups = {
        k: {t: aggregate(rows, v, t) for t in TOLERANCES}
        for k, v in dict(cohorts(), single_control=items()).items()
    }
    sources = [
        FILE,
        REPORT / "rbf-summary.json",
        Path("scripts/rbf_single.py"),
        Path("src/rbf_followup.py"),
        Path("scripts/rbf_followup.py"),
    ]
    save(
        REPORT / "rbf-followup.json",
        dict(
            groups=groups,
            extras=extras,
            controls={k: rows[d, k] for d, k in items()},
            sources={p.as_posix(): digest(p) for p in sources},
        ),
    )
    for k, v in groups.items():
        r = v["36"]
        print(
            k, r["before"], r["extended"]["moves"], r["extended"]["wrong"], r["extended"]["regressions"]
        )
