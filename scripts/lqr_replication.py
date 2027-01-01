"""Second, separately reserved sample for the unchanged LQR model."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.lqr_reserve import FIRST, SECOND, FILE, remaining, fetch, SUMS, save
from scripts.lqr_report import audit, stats, TOLS, FROZEN, REPORT, digest

MANIFEST = Path("configs/lqr-replication.json")


def reserve():
    keys, seen = remaining()
    first = json.loads(FILE.read_text())["records"]
    eligible = set(keys) - set(first)
    seen.update(r["hashes"]["dat"] for r in first.values())
    counts = {}
    for path in (FIRST, SECOND, FILE):
        counts.update(json.loads(path.read_text())["counts"])
    candidates = {
        s: {} for s, c in counts.items() if s.split("/")[1] in eligible and c["N"] >= 100 and c["V"]
    }
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, fn = line.split()
            stem, _, ext = fn.rpartition(".")
            if stem in candidates and ext in ("atr", "dat", "hea"):
                candidates[stem][ext] = h
    rows = {}
    for s in sorted(candidates, key=lambda s: (-counts[s]["V"], -counts[s]["S"], s)):
        k = s.split("/")[1]
        h = candidates[s]
        if k not in rows and len(h) == 3 and h["dat"] not in seen:
            rows[k] = dict(segment=s, hashes=h)
            seen.add(h["dat"])
        if len(rows) == 24:
            break
    if len(rows) != 24:
        raise ValueError("Too few unseen patients")
    return dict(
        records=rows, counts={k: counts[r["segment"]] for k, r in rows.items()}, model=digest(FROZEN)
    )


def replication():
    cfg = json.loads(MANIFEST.read_text())
    if cfg["model"] != digest(FROZEN):
        raise ValueError("Changed model")
    return cfg["records"]


def run():
    data = json.loads(MANIFEST.read_text())
    if reserve() != data:
        raise ValueError("Changed reservation")
    records, changes, misses = {}, {}, {}
    with ProcessPoolExecutor(4) as pool:
        for k, m, c, r in pool.map(audit, [("replication", k) for k in replication()]):
            for _, ms in TOLS:
                np.testing.assert_equal(
                    m[str(ms)]["previous"].sum(1)[:3], [data["counts"][k][n] for n in "NSV"]
                )
            records[k] = m
            changes[k] = c
            misses[k] = r
    files = [MANIFEST, FROZEN, Path("scripts/lqr_replication.py"), REPORT / "lqr-results.json"]
    from scripts.lqr_replay import replay

    keys = [k for k in records if any(e[2] == "combined" for e in changes[k])]
    replayed = {}
    for k in keys:
        _, out = replay((k, data["records"][k]))
        np.testing.assert_equal(out["changes"], sorted(e[3] for e in changes[k] if e[2] == "combined"))
        replayed[k] = out
    result = dict(
        sources={p.as_posix(): digest(p) for p in files},
        summary=stats(records),
        records=records,
        changes=changes,
        misses=misses,
        replayed=replayed,
    )
    save(REPORT / "lqr-replication.json", result)
    print("Combined gains", result["summary"]["100"]["combined"]["gain"], keys)


if __name__ == "__main__":
    import sys

    if "--reserve" in sys.argv:
        cfg = reserve()
        if MANIFEST.exists() and json.loads(MANIFEST.read_text()) != cfg:
            raise ValueError("Changed replication set")
        save(MANIFEST, cfg)
        print(len(cfg["records"]), sum(c["V"] for c in cfg["counts"].values()))
    else:
        from scripts.avd_cache import prepare, cache
        from scripts.lqr_cache import prepare as extract

        records = replication()
        prepare(records)
        cache(records)
        extract(dict(replication=records))
        run()
