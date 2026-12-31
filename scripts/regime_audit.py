"""Re-match complete timelines and separate confirmed N from unscored switches."""

import csv
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.acp_cache import cache
from scripts.dro_report import read
from scripts.regime_train import EXCLUDED, calibration
from scripts.lpr_audit import labels
from scripts.rsn_metrics import measure, reference
from scripts.verify_assets import digest
from src.regime import policy
from src.research import REPORT, save


def sources():
    paths = [
        Path("scripts/regime_audit.py"),
        REPORT / "regime-results.json",
        REPORT / "regime-frozen.json",
        Path("src/regime.py"),
    ]
    return {p.as_posix(): digest(p) for p in paths}


def check(k, r, frozen):
    with np.load(cache(k)) as data:
        grids, d = policy(dict(data), frozen)
    p, base = grids["previous"]
    ix = base == 1
    t, y = reference(k)
    truth = []
    cuts = np.asarray(frozen["strict"])[d["route"]]
    result = {}
    keep = d["eligible"]
    changed = grids["adaptive"][1][ix] == 0
    assert np.array_equal(p[ix][changed], [e[0] for e in r["events"]])
    assert int(keep.sum()) == r["eligible"]
    for tol in (36, 54):
        for name in ("previous", "adaptive"):
            q, pred = grids[name]
            expected = r[str(tol)][name]["cm"]
            np.testing.assert_equal(measure(q, t, y, tol, pred)["cm"], expected)
        ref = labels(p, t, y, tol)[ix]
        truth.append(ref)

        def counts(mask):
            return np.bincount(ref[mask], minlength=6)

        result[str(tol)] = dict(
            all=counts(np.ones_like(keep)),
            eligible=counts(keep),
            switched=counts(changed),
            static=counts(grids["static"][1][ix] == 0),
            conservative=counts(grids["conservative"][1][ix] == 0),
            strict_unknown=counts(keep & (d["score"] + d["shift"] > cuts)),
        )
    return result, dict(d, truth=np.stack(truth))


def table(rows):
    stream = StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(
        [
            "sample",
            "patient",
            "tolerance_ms",
            "calls",
            "eligible",
            "changed",
            "correct_N",
            "lost_S",
            "V",
            "F",
            "unscored",
            "unmatched",
            "static",
            "conservative",
            "pessimistic",
        ]
    )
    for group, records in rows.items():
        for k, r in sorted(records.items()):
            for t, v in r.items():
                w.writerow(
                    [
                        group,
                        k,
                        int(t) * 1000 // 360,
                        sum(v["all"]),
                        sum(v["eligible"]),
                        sum(v["switched"]),
                        *v["switched"],
                        sum(v["static"]),
                        sum(v["conservative"]),
                        sum(v["strict_unknown"]),
                    ]
                )
    return stream.getvalue()


if __name__ == "__main__":
    frozen = read("regime-frozen")
    reports = read("regime-results")["records"]
    rows = {}
    inputs = {}
    for group, records in reports.items():
        rows[group] = {}
        for k, r in records.items():
            if group == "development" and not r["eligible"]:
                continue
            rows[group][k], example = check(k, r, frozen)
            if group == "development" and k != EXCLUDED:
                inputs[k] = example
    for name, value in calibration(inputs, frozen["model"]).items():
        np.testing.assert_equal(value, frozen[name])
    save(REPORT / "regime-audit.json", dict(sources=sources(), records=rows))
    (REPORT / "regime-audit.csv").write_text(table(rows), encoding="utf8", newline="")
