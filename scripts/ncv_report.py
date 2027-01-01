"""Audit the fixed NCV comparator and separately verify timing using annotations."""

import csv
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.hbm_report import summary, table
from scripts.rsn_metrics import measure
from scripts.ncv_cache import load, comparator, prepare
from scripts.ncv_data import initial
from scripts.ncv_train import read, sources, split, TARGETS, digest
from scripts.spv_timing import assess
from src.ncv import MODES, policy, ROUTES, FIELDS
from src.research import REPORT, save

HEADER = "sample patient peak_360hz ref100 ref150 eligible route early following phase rr_scale query context_match v_match margin fixed_scale single_beat changed".split()


def update(before, refs, active):
    delta = np.bincount(refs[active], minlength=6)
    delta[4] = 0
    cm = before.copy()
    cm[:, 1] -= delta
    cm[:, 2] += delta
    if (cm < 0).any():
        raise ValueError("Inconsistent comparator")
    return cm


def audit(k, role, cfg, writer):
    d = load(k)
    a, pred, keep = comparator(k)
    p = a["p"]
    ids = np.flatnonzero(pred == 1)
    args = (p, pred), d["peaks"], d["x"], d["ok"], cfg
    (_, out), details = policy(*args)
    arms = {"previous": pred, "adaptive": out}
    for mode in MODES[1:]:
        arms[mode] = policy(*args, mode)[0][1]
    row = dict(
        dense=True, candidates=len(ids), eligible=details["eligible"].sum(), changes=p[out != pred]
    )
    np.testing.assert_equal(row["changes"], p[ids[details["active"]]])
    f = dict(zip(FIELDS, d["x"].T, strict=True))
    for key in ("36", "54"):
        refs = d["ref" + key]
        np.testing.assert_equal(refs, a["ref" + key][keep])
        before = update(a["cm" + key], a["ref" + key], ~keep)
        old = np.bincount(refs, minlength=6)
        old[4] = 0
        np.testing.assert_equal(old, before[:, 1])
        row[key] = {}
        for name, calls in arms.items():
            changed = calls[ids] == 2
            cm = update(before, refs, changed)
            if changed.any() or (name == "previous" and not keep.all()):
                np.testing.assert_equal(cm, measure(p, a["t"], a["y"], int(key), calls)["cm"])
            row[key][name] = dict(cm=cm, calls=[(calls == c).sum() for c in (1, 2)])
        error = refs == 2
        recovered = error & details["active"]
        row["audit" + key] = dict(
            errors=error.sum(),
            eligible=(error & details["eligible"]).sum(),
            accepted=np.bincount(refs[details["active"]], minlength=6),
            short_errors=(error & d["ok"] & (f["following"] <= 0.85)).sum(),
            short_recovered=(recovered & (f["following"] <= 0.85)).sum(),
            short_cycle=(recovered & (f["phase"] < 1.90)).sum(),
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
                *[
                    f[n][i]
                    for n in (
                        "early",
                        "following",
                        "phase",
                        "rr_scale",
                        "query",
                        "context_match",
                        "v_match",
                    )
                ],
                details["margin"][i],
                *[int(arms[name][ids[i]] == 2) for name in ("fixed_scale", "single_beat", "adaptive")],
            ]
        )
    return row


def verify(records):
    seen = set()
    for prefix in ("spv", "spv-confirmation"):
        with (REPORT / f"{prefix}-patients.csv").open() as stream:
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


def run():
    cfg = read("ncv-frozen")
    if cfg["sources"] != sources():
        raise ValueError("Changed source or reservation")
    dev, held = split()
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
        (REPORT / f"ncv-{name}.csv").write_text(text, encoding="utf8", newline="")
    ledger = list(csv.DictReader(StringIO(stream.getvalue())))
    files = [
        Path("scripts/ncv_report.py"),
        Path("scripts/rsn_metrics.py"),
        Path("scripts/hbm_report.py"),
        Path("scripts/spv_timing.py"),
        REPORT / "ncv-frozen.json",
        REPORT / "ncv-events.csv",
        REPORT / "ncv-patients.csv",
    ]
    save(
        REPORT / "ncv-results.json",
        dict(
            sources={f.as_posix(): digest(f) for f in files},
            groups={n: summary(g) for n, g in groups.items()},
            timing={role: assess([e for e in ledger if e["sample"] == role]) for role in records},
            cases={
                k: dict(changes=r["changes"], at100=r["audit36"], at150=r["audit54"])
                for g in records.values()
                for k, r in g.items()
                if len(r["changes"]) or k in held or k in TARGETS
            },
        ),
    )


if __name__ == "__main__":
    run()
