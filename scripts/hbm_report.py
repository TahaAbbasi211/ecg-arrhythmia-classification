"""Audit PIC versus single and multiple prototypes at both reference tolerances."""

import csv
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.hbm_train import split, sources, read, TARGETS, digest
from scripts.hbm_cache import prepare
from scripts.rsn_metrics import measure
from scripts.lpr_audit import labels
from scripts.acp_report import summarize, table
from scripts.bcm_data import initial
from src.hbm import policy, GROUPS
from src.research import REPORT, RUN, save


def audit(k, role, cfg, writer, baseline):
    with np.load(RUN / f"hbm-{k}.npz") as f:
        d = dict(f)
    p, pred, t, y = [d[n] for n in ("p", "pred", "t", "y")]
    arms = {"previous": pred}
    for mode, name in (("single", "single"), ("multi", "adaptive")):
        (_, arms[name]), info = policy(
            (p, pred), d["peaks"], d["x"], d["ok"] & d[mode + "_ok"], d[mode], cfg[mode]
        )
    row = dict(
        dense=True,
        candidates=len(d["peaks"]),
        eligible=info["eligible"].sum(),
        changes=p[pred != arms["adaptive"]],
    )
    np.testing.assert_equal(row["changes"], d["peaks"][info["active"]])
    for key in ("36", "54"):
        refs = d["ref" + key]
        np.testing.assert_equal(labels(p, t, y, int(key))[pred == 1], refs)
        before = measure(p, t, y, int(key), pred)["cm"]
        if role == "development":
            np.testing.assert_equal(before, baseline[k][key]["adaptive"]["cm"])
        else:
            np.testing.assert_equal(before.sum(1)[:3], [baseline[k][c] for c in "NSV"])
        row[key] = {}
        for name, calls in arms.items():
            changed = calls[pred == 1] == 2
            delta = np.bincount(refs[changed], minlength=6)
            delta[4] = 0
            cm = before.copy()
            cm[:, 1] -= delta
            cm[:, 2] += delta
            if changed.any():
                np.testing.assert_equal(cm, measure(p, t, y, int(key), calls)["cm"])
            row[key][name] = dict(cm=cm, calls=[(calls == c).sum() for c in (1, 2)])
        row["audit" + key] = dict(
            errors=(refs == 2).sum(),
            eligible=((refs == 2) & info["eligible"]).sum(),
            accepted=np.bincount(refs[info["active"]], minlength=6),
            single=np.bincount(refs[arms["single"][pred == 1] == 2], minlength=6),
        )
    for j, i in enumerate(np.flatnonzero(pred == 1)):
        writer.writerow(
            [
                role,
                k,
                p[i],
                *["NSVFQU"[d["ref" + key][j]] for key in ("36", "54")],
                int(info["eligible"][j]),
                GROUPS[info["group"][j]],
                *d["multi"][j, :2],
                *[info[n][j] for n in ("score", "risk", "margin")],
                int(arms["single"][i] == 2),
                int(info["active"][j]),
            ]
        )
    return row


def summary(rows):
    report = summarize(rows)
    report["eligible"] = sum(r["eligible"] for r in rows.values())
    for key in ("36", "54"):
        data = [r["audit" + key] for r in rows.values()]
        report[key]["coverage"] = {n: np.sum([r[n] for r in data], axis=0) for n in data[0]}
        report[key]["patients_with_errors"] = sum(int(r["errors"] > 0) for r in data)
    return report


if __name__ == "__main__":
    cfg = read("hbm-frozen")
    if cfg["sources"] != sources():
        raise ValueError("Frozen experiment changed")
    old, held = split()
    prepare(held, True)
    prior = read("pic-results")["records"]
    prior = prior["development"] | prior["held"] | read("pic-replication")["records"]
    records = {}
    stream = StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(
        "sample patient peak_360hz ref100 ref150 eligible group distance_v distance_n score risk margin single changed".split()
    )
    for role, keys, baseline in (("held", held, initial()["counts"]), ("development", old, prior)):
        rows = {k: audit(k, role, cfg, w, baseline) for k in keys}
        print(role, len(rows), sum(len(r["changes"]) for r in rows.values()), flush=True)
        records[role] = rows
    groups = dict(
        records, without_targets={k: r for k, r in records["development"].items() if k not in TARGETS}
    )
    for name, text in (("events", stream.getvalue()), ("patients", table(records))):
        (REPORT / f"hbm-{name}.csv").write_text(text, encoding="utf8", newline="")
    files = [
        Path("scripts/hbm_report.py"),
        REPORT / "hbm-frozen.json",
        REPORT / "hbm-events.csv",
        REPORT / "hbm-patients.csv",
        Path("scripts/rsn_metrics.py"),
    ]
    save(
        REPORT / "hbm-results.json",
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
