"""Reserve an additional native comparison and score guarded decisions from raw signals."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import numpy as np
from scripts.nqr_replication import (
    FILE as EXTRA,
    POOLS,
    read,
    verify_split,
    relative,
    initial,
    digest,
    save,
    REPORT,
    summarize,
    table,
    log,
)
from scripts.cpt_cache import build as restore
from scripts.apv_native import build as predict
from scripts.nqr_report import audit
from scripts.nqr_cache import row as restore_row
from src.nqr_guard import guarded, accepts
from src.nqr import policy, FIELDS
from scripts.rsn_metrics import measure

FILE = Path("configs/nqr-guard.json")


def select():
    cfg = read("nqr-frozen")
    groups = verify_split(cfg)
    used = set().union(
        *groups.values(),
        *read("bcm-results")["records"].values(),
        cfg["model"]["patients"],
        read("lav-bank")["patient"],
    )
    seen = {r["hashes"]["dat"] for g in groups.values() for r in g.values()}
    earlier = json.loads(EXTRA.read_text())["records"]
    used.update(earlier)
    seen.update(r["hashes"]["dat"] for r in earlier.values())
    available = {}
    for path in POOLS:
        pool = json.loads(path.read_text())
        for k, r in pool["records"].items():
            if k not in used and r["dat"] not in seen and not pool["yield"][k]["sparse"]:
                available[k] = dict(segment=relative(k), hashes=r)
                seen.add(r["dat"])
    counts = initial()["counts"]
    roles = {}
    for role, n in (("mixed", 12), ("ventricular", 8), ("control", 4)):

        def priority(k):
            c = counts[k]
            if role == "mixed":
                return min(c["V"], c["S"])
            if role == "control":
                return c["S"] if not c["V"] else 0
            return c["pattern"]

        pool = [k for k in available if k not in roles and priority(k) > 0]
        if len(pool) < n:
            raise ValueError("Insufficient independent patients")
        for k in sorted(pool, key=lambda k: (-priority(k), k))[:n]:
            roles[k] = role
    return dict(arm="guarded", roles=roles, records={k: available[k] for k in roles})


def sources():
    files = [
        *POOLS,
        FILE,
        EXTRA,
        Path("scripts/nqr_guard.py"),
        Path("src/nqr_guard.py"),
        Path("scripts/nqr_replication.py"),
        REPORT / "nqr-replication.json",
        Path("scripts/nqr_report.py"),
        REPORT / "nqr-frozen.json",
        REPORT / "nqr-results.json",
    ]
    return {f.as_posix(): digest(f) for f in files}


def allowed(e):
    data = dict(zip(FIELDS, e[4:], strict=True))
    return accepts(e[1], data["width_rel"], data["near_v"])


def apply_guard(r):
    events = [e for e in r["events"] if allowed(e)]
    out = dict(r, events=events)
    for j, t in enumerate(("36", "54"), 2):
        before = r[t]["previous"]
        cm = np.array(before["cm"])
        delta = np.bincount(["NSVFQU".index(e[j]) for e in events], minlength=6)
        delta[4] = 0
        cm[:, 1] -= delta
        cm[:, 2] += delta
        calls = np.array(before["calls"]) + [-len(events), len(events)]
        out[t] = dict(previous=before, adaptive=dict(cm=cm, calls=calls))
    return out


def evaluate(item):
    k, r = item
    predict(item)
    restore(item)
    cfg = read("nqr-frozen")
    d, (p, pred, t, y) = restore_row(k)
    grids, info = policy((p, pred), d["peaks"], d["x"], d["ok"], cfg)
    _, out = guarded(grids, info)
    cfg["limits"] = np.asarray(cfg["limits"]) + 0.025
    strict = audit(k, cfg)
    result = apply_guard(strict)
    np.testing.assert_equal(p[out != pred], [e[0] for e in result["events"]])
    ref = initial()["counts"][k]
    for tol in ("36", "54"):
        cm = measure(p, t, y, int(tol), out)["cm"]
        np.testing.assert_equal(cm, result[tol]["adaptive"]["cm"])
        np.testing.assert_equal(cm.sum(1)[:3], [ref[c] for c in "NSV"])
    result["withheld"] = [e for e in strict["events"] if not allowed(e)]
    return result


if __name__ == "__main__":
    data = select()
    if data != json.loads(FILE.read_text()):
        raise ValueError("Changed external cohort")
    records = data["records"]
    with ProcessPoolExecutor(4) as pool:
        jobs = {pool.submit(evaluate, item): item[0] for item in records.items()}
        results = {}
        for future in as_completed(jobs):
            k = jobs[future]
            results[k] = future.result()
            print(len(results), k, flush=True)
    rows = {k: results[k] for k in records}
    save(
        REPORT / "nqr-guard.json",
        dict(sources=sources(), arm="guarded", records=rows, summary=summarize(rows)),
    )
    for name, render in (("patients", table), ("events", log)):
        (REPORT / f"nqr-guard-{name}.csv").write_text(
            render({"guard": rows}), encoding="utf8", newline=""
        )
