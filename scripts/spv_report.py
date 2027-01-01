"""Audit residual calls against HBM at the original 100 and 150 ms tolerances."""

import argparse
import csv
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.hbm_report import summary, table
from scripts.rsn_metrics import measure
from scripts.spv_cache import load, prepare
from scripts.spv_data import initial
from scripts.spv_train import read, sources, split, TARGETS, digest
from src.spv import MODES, policy, ROUTES, FIELDS
from src.research import REPORT, save

HEADER = "sample patient peak_360hz ref100 ref150 eligible route offset_ms coupling following margin global unaligned aligned changed".split()


def audit(k, role, cfg, writer):
    d = load(k)
    p, pred = d["p"], d["pred"]
    ids = np.flatnonzero(pred == 1)
    views = {n: (d[n], d[n + "_ok"]) for n in MODES}
    args = (p, pred), d["peaks"], views, cfg
    (_, out), details = policy(*args)
    aligned = pred.copy()
    aligned[ids[details["aligned_only"]]] = 2
    arms = {"previous": pred, "adaptive": out, "aligned": aligned}
    for mode in MODES[1:]:
        arms[mode] = policy(*args, mode)[0][1]
    row = dict(
        dense=True, candidates=len(ids), eligible=details["eligible"].sum(), changes=p[out != pred]
    )
    np.testing.assert_equal(row["changes"], p[ids[details["active"]]])
    f = dict(zip(FIELDS, d["adaptive"].T, strict=True))
    for key in ("36", "54"):
        refs = d["ref" + key]
        before = d["cm" + key]
        old = np.bincount(refs, minlength=6)
        old[4] = 0
        np.testing.assert_equal(old, before[:, 1])
        row[key] = {}
        for name, calls in arms.items():
            changed = calls[ids] == 2
            delta = np.bincount(refs[changed], minlength=6)
            delta[4] = 0
            cm = before.copy()
            cm[:, 1] -= delta
            cm[:, 2] += delta
            if changed.any():
                np.testing.assert_equal(cm, measure(p, d["t"], d["y"], int(key), calls)["cm"])
            row[key][name] = dict(cm=cm, calls=[(calls == c).sum() for c in (1, 2)])
        error = refs == 2
        recovered = error & details["active"]
        row["audit" + key] = dict(
            errors=error.sum(),
            eligible=(error & details["eligible"]).sum(),
            accepted=np.bincount(refs[details["active"]], minlength=6),
            short_errors=(error & d["adaptive_ok"] & (f["pause"] <= 0.85)).sum(),
            short_recovered=(recovered & (f["pause"] <= 0.85)).sum(),
            below_local_rr=(recovered & (f["pause"] < 1)).sum(),
            short_cycle=(recovered & (f["pause"] + f["coupling"] < 1.90)).sum(),
        )
    for i, peak in enumerate(d["peaks"]):
        writer.writerow(
            [
                role,
                k,
                peak,
                *["NSVFQU"[d["ref" + key][i]] for key in ("36", "54")],
                int(details["eligible"][i]),
                ROUTES[details["route"][i]],
                f["offset"][i],
                f["coupling"][i],
                f["pause"][i],
                details["margin"][i],
                *[
                    int(arms[name][ids[i]] == 2)
                    for name in ("global", "unaligned", "aligned", "adaptive")
                ],
            ]
        )
    return row


def verify(records):
    seen = set()
    with (REPORT / "hbm-patients.csv").open() as stream:
        for e in csv.DictReader(stream):
            k = e["patient"]
            key = "36" if e["tolerance_ms"] == "100" else "54"
            cm = records["development"][k][key]["previous"]["cm"]
            i = "NSV".index(e["class"])
            np.testing.assert_equal(
                [cm[i, i], cm[:, i].sum() - cm[i, i], cm[i].sum()],
                [int(e[n]) for n in ("adaptive_tp", "adaptive_fp", "references")],
            )
            seen.add(k)
    if seen != records["development"].keys():
        raise ValueError("Incomplete comparator")
    counts = initial()["counts"]
    for k, row in records["held"].items():
        for key in ("36", "54"):
            np.testing.assert_equal(row[key]["previous"]["cm"].sum(1)[:3], [counts[k][c] for c in "NSV"])


def run(cached=False):
    cfg = read("spv-frozen")
    if cfg["sources"] != sources():
        raise ValueError("Changed source or reservation")
    dev, held = split()
    if not cached:
        prepare(held)
    stream = StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(HEADER)
    records = {}
    for role, keys in (("held", held), ("development", dev)):
        rows = {k: audit(k, role, cfg, w) for k in keys}
        print(role, len(keys), sum(len(r["changes"]) for r in rows.values()), flush=True)
        records[role] = rows
    verify(records)
    groups = dict(
        records, without_targets={k: r for k, r in records["development"].items() if k not in TARGETS}
    )
    for name, text in (("events", stream.getvalue()), ("patients", table(records))):
        (REPORT / f"spv-{name}.csv").write_text(text, encoding="utf8", newline="")
    files = [
        Path("scripts/spv_report.py"),
        Path("scripts/rsn_metrics.py"),
        Path("scripts/hbm_report.py"),
        REPORT / "spv-frozen.json",
        REPORT / "spv-events.csv",
        REPORT / "spv-patients.csv",
    ]
    save(
        REPORT / "spv-results.json",
        dict(
            sources={f.as_posix(): digest(f) for f in files},
            groups={n: summary(g) for n, g in groups.items()},
            cases={
                k: dict(changes=r["changes"], at100=r["audit36"], at150=r["audit54"])
                for g in records.values()
                for k, r in g.items()
                if len(r["changes"]) or k in held or k in TARGETS
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true", help="Use precomputed held features")
    run(parser.parse_args().cached)
