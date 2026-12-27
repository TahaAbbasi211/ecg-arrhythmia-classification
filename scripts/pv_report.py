"""Re-match detections after exclusion and report boundary-sensitive, paired V outcomes."""

import json
import numpy as np
from scripts.dro_report import read
from scripts.pv_base import DEV, HOLD, events, metadata
from scripts.pv_cache import cache_file
from scripts.pv_followup import FOLLOW
from scripts.pv_freeze import protocol
from scripts.s_data import references
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from scripts.pv_replication import records as replication, REPEAT, MANIFEST
from src.peak_validation import MODES, masks, distance
from src.peak_risk import veto
from src.peak_burst import sustained
from src.research import CFG, REPORT, save


def score(p, base, times, labels):
    y, missed = references(p, times, labels)
    return events(y, base, missed), y


def measure(row, model):
    p, base, times, labels, x = [row[k] for k in ("p", "base", "times", "labels", "x")]
    if not len(times) or (np.diff(p) <= 0).any() or (np.diff(times) < 0).any():
        raise ValueError("Invalid timeline or reference span")
    decisions = masks(base, x)
    extra = veto(base, x, model) & ~decisions["adaptive"]
    decisions["learned"] = decisions["adaptive"] | extra
    decisions["burst"] = decisions["adaptive"] | sustained(p, extra)
    before, y = score(p, base, times, labels)
    np.testing.assert_array_equal(before, row["cm"])
    np.testing.assert_array_equal(y, row["y"])
    # The span includes one matching tolerance at either end. Every
    # excluded outer detection must have been unmatched.
    inside = (p >= times[0] - CFG["tolerance"]) & (p <= times[-1] + CFG["tolerance"])
    near = distance(p, times) <= 720
    if np.any(y[~inside] != 5):
        raise ValueError("Span excludes a possible match")
    rows = {}
    for mode, remove in dict(before=np.zeros(len(p), bool), **decisions).items():
        if remove.any():
            cm, after = score(p[~remove], base[~remove], times, labels)
            np.testing.assert_array_equal(after, y[~remove])
        else:
            cm = before.copy()
        span = cm.copy()
        span[5] -= np.bincount(base[~inside & ~remove], minlength=7)
        if (span < 0).any():
            raise ValueError("Invalid span")
        np.testing.assert_array_equal(before[:4].sum(1), cm[:4].sum(1))
        local = cm.copy()
        local[5] -= np.bincount(base[~near & ~remove], minlength=7)
        rows[mode] = dict(full=cm, span=span, near=local, removed=np.bincount(y[remove], minlength=6))
    return dict(first=int(times[0]), last=int(times[-1]), rows=rows)


def performance(cm):
    pooled = cm.sum(0)
    return dict(
        **{k: v for k, v in summary(pooled).items() if k in "NSVF"},
        false_v=int(pooled[:, 2].sum() - pooled[2, 2]),
        unmatched_v=int(pooled[5, 2]),
        extra=int(pooled[5].sum()),
        missed=int(pooled[:4, 5].sum()),
    )


def paired(before, after):
    a = before[:, :, 2].sum(1) - before[:, 2, 2]
    b = after[:, :, 2].sum(1) - after[:, 2, 2]
    rng = np.random.default_rng(CFG["seed"])
    samples = rng.integers(len(a), size=(10000, len(a)))
    den = a[samples].sum(1)
    gain = (a - b)[samples].sum(1)
    valid = den > 0
    return dict(
        benefit=int((b < a).sum()),
        worse=int((b > a).sum()),
        lost_v=int((after[:, 2, 2] < before[:, 2, 2]).sum()),
        additional_misses=int((after[:, :4, 5] > before[:, :4, 5]).any(1).sum()),
        reduction=float(1 - b.sum() / a.sum()) if a.sum() else None,
        interval=np.percentile(gain[valid] / den[valid], [2.5, 97.5]).tolist() if valid.any() else None,
        valid_draws=int(valid.sum()),
    )


def aggregate(records, view):
    matrices = {
        k: np.stack([v["rows"][k][view] for v in records.values()])
        for k in ("before", *MODES, "learned", "burst")
    }
    before = matrices["before"]
    result = {}
    for k, cm in matrices.items():
        stats = paired(before, cm)
        removed = np.sum([v["rows"][k]["removed"] for v in records.values()], axis=0)
        stable = np.array_equal(before[:, :, [0, 1, 3]], cm[:, :, [0, 1, 3]])
        result[k] = dict(
            **performance(cm),
            **stats,
            protected_columns=stable,
            guard=bool(stable and not stats["additional_misses"] and not stats["lost_v"]),
        )
        if view == "full":
            result[k]["removed"] = removed
    return result


def main():
    cfg = read("pv-frozen")["protocol"]
    if cfg != protocol():
        raise ValueError("Changed validator or source")
    details = {}
    report = {}
    risk = read("pv-risk")
    if risk["parent"] != digest(REPORT / "pv-frozen.json"):
        raise ValueError("Changed risk protocol")
    for db in (DEV, *cfg["evaluation"], REPEAT):
        records = {}
        sources = replication() if db == REPEAT else metadata(HOLD if db == FOLLOW else db)
        for key, ref in sources.items():
            with np.load(cache_file(db, key)) as row:
                if db not in (FOLLOW, REPEAT):
                    np.testing.assert_array_equal(row["cm"], ref["cm"])
                records[key] = measure(row, risk["model"])
        details[db] = records
        result = {v: aggregate(records, v) for v in (*cfg["views"], "near")}
        report[db] = dict(n=len(records), **result)
        for k, r in result["full"].items():
            print(
                db,
                k,
                r["false_v"],
                r["unmatched_v"],
                r["removed"],
                result["span"][k]["false_v"],
                flush=True,
            )
    path = REPORT / "pv-records.json"
    path.write_text(
        json.dumps(details, default=lambda v: v.tolist(), allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf8",
    )
    save(
        REPORT / "pv-summary.json",
        dict(
            frozen=digest(REPORT / "pv-frozen.json"),
            risk=digest(REPORT / "pv-risk.json"),
            replication=digest(MANIFEST),
            records=digest(path),
            cohorts=report,
        ),
    )


if __name__ == "__main__":
    main()
