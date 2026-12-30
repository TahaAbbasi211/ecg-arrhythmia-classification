"""Freeze the threshold using previously studied participants only."""

from pathlib import Path
import numpy as np
from scripts.acp_cache import cache
from scripts.arm_data import used, download
from scripts.dro_report import read
from scripts.lpr_audit import labels, reference
from scripts.verify_assets import digest
from src.arm import evidence, cutoff
from src.research import REPORT, save


def development():
    old = read("acp-results")["records"]
    return old["development"] | old["held"] | read("acp-replication")["records"]


def sources():
    files = [
        Path("src/arm.py"),
        Path("scripts/arm_calibrate.py"),
        Path("scripts/arm_data.py"),
        REPORT / "acp-results.json",
        REPORT / "acp-replication.json",
    ]
    return {p.as_posix(): digest(p) for p in files}


def patient(k, hashes):
    download((k, hashes))
    with np.load(cache(k)) as f:
        a = dict(f)
    (p, _), d = evidence(a)
    scores = np.empty(0)
    if (d["eligible"] | d["supported"]).any():
        t, y = reference(k)
        match = [labels(p, t, y, tol)[a["query"]] == 1 for tol in (36, 54)]
        true = match[0] | match[1]
        if (true & d["supported"]).any():
            raise ValueError("Unsafe timing route on development")
        scores = d["score"][true & d["eligible"]]
    return dict(
        timing=int(d["supported"].sum()),
        candidates=int(d["eligible"].sum()),
        protected=len(scores),
        maximum=float(scores.max(initial=0)),
    )


def calibrate(rows):
    maxima = [r["maximum"] for r in rows.values()]
    threshold = cutoff(maxima)
    omitted = {}
    for i, (k, r) in enumerate(rows.items()):
        limit = cutoff(maxima[:i] + maxima[i + 1 :])
        if limit != threshold:
            omitted[k] = dict(threshold=limit, would_lose_s=r["maximum"] > limit)
    return dict(threshold=threshold, changed_when_omitted=omitted, patients=rows)


if __name__ == "__main__":
    hashes = used()
    data = {k: patient(k, hashes[k]) for k in sorted(development())}
    frozen = calibrate(data)
    print(frozen["threshold"], frozen["changed_when_omitted"])
    save(REPORT / "arm-frozen.json", dict(sources=sources(), **frozen))
