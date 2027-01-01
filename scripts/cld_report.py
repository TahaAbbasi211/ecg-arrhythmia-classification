"""Audit the residual S grid against the previous classifier and both tolerances."""

import csv
import json
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.cld_train import FILE, TARGETS, REPORT, digest
from scripts.cld_cache import annotated
from scripts.cld_held import split
from scripts.ncv_cache import comparator, load, read
from scripts.ncv_report import summary, table, update, measure
from scripts.spv_timing import intervals, match_peaks_1to1
from src.ncv import policy as baseline
from src.cld import policy, decide, ROUTES, MODES
from src.research import save

HEADER = "sample patient peak_360hz ref100 ref150 five_beat eligible route cycle share control_distance ventricular_distance transfer penalty margin local pooled uncoupled changed".split()


def prior(k, r):
    if r is not None:
        d = annotated(k, r)
        d["peaks"] = d["p"][d["pred"] == 1]
        for t in ("36", "54"):
            d["cm" + t] = measure(d["p"], d["t"], d["y"], int(t), d["pred"])["cm"]
        return d
    a, pred, keep = comparator(k)
    d = load(k)
    (_, out), info = baseline((a["p"], pred), d["peaks"], d["x"], d["ok"], read("ncv-frozen"))
    retained = ~info["active"]
    row = {key: v[retained] for key, v in d.items()}
    for t in ("36", "54"):
        before = update(a["cm" + t], a["ref" + t], ~keep)
        row["cm" + t] = update(before, d["ref" + t], ~retained)
    return dict(row, p=a["p"], t=a["t"], y=a["y"], pred=out)


def audit(k, r, role, cfg, w):
    d = prior(k, r)
    p, pred = d["p"], d["pred"]
    ids = np.flatnonzero(pred == 1)
    (_, out), info, c = policy((p, pred), d["peaks"], d["x"], d["ok"], k, cfg)
    active = info["active"]
    arms = {"previous": np.zeros(len(ids), bool), "adaptive": active}
    for mode in MODES[1:]:
        arms[mode] = decide(c, cfg["limits"][mode], mode)["active"]
    np.testing.assert_equal(p[out != pred], p[ids[active]])
    row = dict(
        dense=True,
        candidates=len(ids),
        eligible=info["eligible"].sum(),
        changes=p[out != pred],
        timing=[],
    )
    for key in ("36", "54"):
        refs = d["ref" + key]
        before = d["cm" + key]
        old = np.bincount(refs, minlength=6)
        old[4] = 0
        np.testing.assert_equal(old, before[:, 1])
        row[key] = {}
        for mode, mask in arms.items():
            calls = pred.copy()
            calls[ids[mask]] = 2
            cm = update(before, refs, mask)
            if mask.any():
                np.testing.assert_equal(cm, measure(p, d["t"], d["y"], int(key), calls)["cm"])
            row[key][mode] = dict(cm=cm, calls=[(calls == j).sum() for j in (1, 2)])
        error = refs == 2
        row["audit" + key] = dict(
            errors=error.sum(),
            eligible=(error & info["eligible"]).sum(),
            accepted=np.bincount(refs[active], minlength=6),
        )
    if active.any():
        matches = [dict(match_peaks_1to1(d["t"], p, tolerance=t)) for t in (36, 54)]
        for idx in ids[active]:
            j = matches[0].get(idx)
            verified = j is not None and j == matches[1].get(idx) and d["y"][j] == 2
            row["timing"].append(
                dict(
                    peak=p[idx],
                    verified=verified,
                    reference=intervals(d["t"], d["y"], j) if verified else None,
                )
            )
    for j, peak in enumerate(d["peaks"]):
        valid = info["eligible"][j]
        w.writerow(
            [
                role,
                k,
                peak,
                *["NSVFQU"[d["ref" + t][j]] for t in ("36", "54")],
                int(d["ok"][j]),
                int(valid),
                ROUTES[info["route"][j]] if valid else "",
                c["cycle"][j],
                c["share"][j],
                *c["distance"][j],
                c["transfer"][j],
                c["penalty"][j],
                info["margin"][j] if valid else "",
                *[int(arms[m][j]) for m in (*MODES[1:], "adaptive")],
            ]
        )
    return row


def verify(records):
    seen = set()
    for prefix in ("ncv", "ncv-confirmation"):
        with (REPORT / f"{prefix}-patients.csv").open() as stream:
            for e in csv.DictReader(stream):
                k = e["patient"]
                t = "36" if e["tolerance_ms"] == "100" else "54"
                cm = records["development"][k][t]["previous"]["cm"]
                i = "NSV".index(e["class"])
                np.testing.assert_equal(
                    [cm[i, i], cm[:, i].sum() - cm[i, i], cm[i].sum()],
                    [int(e[n]) for n in ("adaptive_tp", "adaptive_fp", "references")],
                )
                seen.add(k)
    if seen != records["development"].keys():
        raise ValueError("Incomplete comparator")
    data = json.loads(FILE.read_text())
    for k, row in records["held"].items():
        counts = data["counts"][data["records"][k]["segment"]]
        for t in ("36", "54"):
            np.testing.assert_equal(row[t]["previous"]["cm"].sum(1)[:3], [counts[n] for n in "NSV"])


def run():
    dev, held = split()
    cfg = read("cld-frozen")
    stream = StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(HEADER)
    records = {}
    for role, keys in (("held", held), ("development", dev)):
        rows = {k: audit(k, r, role, cfg, w) for k, r in keys.items()}
        records[role] = rows
        print(role, len(keys), summary(rows)["36"]["coverage"], flush=True)
    verify(records)
    for name, text in (("events", stream.getvalue()), ("patients", table(records))):
        (REPORT / f"cld-{name}.csv").write_text(text, encoding="utf-8", newline="")
    groups = dict(
        records, without_targets={k: r for k, r in records["development"].items() if k not in TARGETS}
    )
    files = [
        Path(f"scripts/{n}.py")
        for n in ("cld_report", "cld_held", "rsn_metrics", "spv_timing", "ncv_report", "hbm_report")
    ]
    files.extend(
        REPORT / n
        for n in (
            "cld-events.csv",
            "cld-patients.csv",
            "cld-frozen.json",
            "ncv-patients.csv",
            "ncv-confirmation-patients.csv",
        )
    )
    save(
        REPORT / "cld-results.json",
        dict(
            sources={p.as_posix(): digest(p) for p in files},
            groups={n: summary(g) for n, g in groups.items()},
            cases={
                k: dict(changes=r["changes"], timing=r["timing"], at100=r["audit36"], at150=r["audit54"])
                for g in records.values()
                for k, r in g.items()
                if k in held or k in TARGETS or len(r["changes"])
            },
        ),
    )


if __name__ == "__main__":
    run()
