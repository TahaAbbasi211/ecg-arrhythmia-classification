"""Evaluate the frozen NCV policy directly on a later segment per new patient."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import wfdb
from scripts.ibv_followup import download, waveform
from scripts.lpr_audit import labels
from scripts.ncv_report import summary, table
from scripts.ncv_reserve import FILE, fetch, unused
from scripts.ncv_review import infer
from scripts.ncv_train import split, digest, read, sources
from scripts.rsn_metrics import measure
from scripts.spv_timing import intervals, match_peaks_1to1
from src.ncv import FIELDS, ROUTES
from src.research import REPORT, save


def confirmation():
    d = json.loads(FILE.read_text())
    keys, seen = unused()
    dev, first = split()
    records = d["records"]
    hashes = {r["hashes"]["dat"] for r in records.values()}
    if (
        len(records) != 24
        or len(hashes - seen) != 24
        or not set(records) <= set(keys)
        or set(records).intersection(set(dev) | set(first))
        or any(r["segment"].split("/")[1] != k for k, r in records.items())
        or records.keys() != d["screen"].keys()
    ):
        raise ValueError("Invalid replication sample")
    return {k: r for k, r in records.items() if not d["screen"][k]["sparse"]}


def evaluate(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    download(item)
    signal, fs = waveform(r)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        p, before, after, info, x, ok = infer(signal, fs, "icentia-" + k)
    ids = np.flatnonzero(before == 1)
    change = info["active"]
    np.testing.assert_equal(p[before != after], p[ids[change]])
    if (after[ids[change]] != 2).any():
        raise ValueError("Unexpected change")

    path = fetch(r["segment"] + ".atr", r["hashes"]["atr"])
    ann = wfdb.rdann(str(path.with_suffix("")), "atr")
    keep = np.flatnonzero(np.asarray(ann.symbol) != "+")
    t = np.rint(ann.sample[keep] * 360 / fs).astype(int)
    y = np.array(["NSVFQ".index(ann.symbol[i]) for i in keep], int)
    row = dict(dense=True, candidates=len(ids), eligible=info["eligible"].sum(), events=[])
    f = dict(zip(FIELDS, x.T, strict=True))
    refs = []
    matches = []
    for tol in (36, 54):
        key = str(tol)
        row[key] = {
            name: dict(cm=measure(p, t, y, tol, pred)["cm"], calls=[(pred == c).sum() for c in (1, 2)])
            for name, pred in (("previous", before), ("adaptive", after))
        }
        ref = labels(p, t, y, tol)[ids]
        refs.append(ref)
        matches.append(dict(match_peaks_1to1(t, p, tolerance=tol)))
        err = ref == 2
        recovered = err & change
        short = ok & (f["following"] <= 0.85)
        row["audit" + key] = dict(
            errors=err.sum(),
            eligible=(err & info["eligible"]).sum(),
            accepted=np.bincount(ref[change], minlength=6),
            short_errors=(err & short).sum(),
            short_recovered=(recovered & short).sum(),
            short_cycle=(recovered & (f["phase"] < 1.90)).sum(),
        )
    for i in np.flatnonzero(change | (refs[0] == 2) | (refs[1] == 2)):
        j = matches[0].get(ids[i])
        verified = j is not None and j == matches[1].get(ids[i]) and y[j] == 2
        row["events"].append(
            dict(
                peak=p[ids[i]],
                reference=[int(v[i]) for v in refs],
                changed=change[i],
                eligible=info["eligible"][i],
                route=ROUTES[info["route"][i]],
                margin=info["margin"][i],
                timing=intervals(t, y, j) if verified else None,
            )
        )
    return row


if __name__ == "__main__":
    if read("ncv-frozen")["sources"] != sources():
        raise ValueError("Calibration changed")
    cohort = confirmation()
    counts = json.loads(FILE.read_text())["counts"]
    rows = {}
    with ProcessPoolExecutor(4) as pool:
        for k, r in zip(cohort, pool.map(evaluate, cohort.items()), strict=True):
            c = counts[cohort[k]["segment"]]
            for t in ("36", "54"):
                np.testing.assert_equal(r[t]["previous"]["cm"].sum(1)[:3], [c[n] for n in "NSV"])
            rows[k] = r
            print(k, r["audit36"]["errors"], r["audit36"]["accepted"], flush=True)
    path = REPORT / "ncv-confirmation-patients.csv"
    path.write_text(table(dict(confirmation=rows)), encoding="utf-8", newline="")
    files = [
        FILE,
        path,
        REPORT / "ncv-frozen.json",
        REPORT / "ncv-results.json",
        *[Path(f"scripts/ncv_{n}.py") for n in ("reserve", "confirmation", "review")],
    ]
    save(
        REPORT / "ncv-confirmation.json",
        dict(sources={f.as_posix(): digest(f) for f in files}, group=summary(rows), records=rows),
    )
