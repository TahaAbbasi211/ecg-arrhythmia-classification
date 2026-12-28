"""Evaluate the frozen S/V policies and pooled patient outcomes on the fixed peak grid."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
import wfdb
from scripts.br_report import apply_moves, measure, regressions
from scripts.dro_report import read
from scripts.p_external import patient_map
from scripts.pv_report import performance
from scripts.qv_cache import keys
from scripts.qv_temporal import CLUSTERS
from scripts.s_incart import identity
from scripts.svc_cache import timeline, path
from scripts.svc_train import protocol
from scripts.verify_assets import digest
from src.datasets import spec
from src.research import REPORT, save
from src.sv_boundary import predict
from src.sv_safety import guarded

MODES = ("initial", "guarded", "plain", "fixed", "uncapped")
TOLERANCES = ("36", "54")


@lru_cache(None)
def inputs():
    return read("svc-frozen"), read("pr-records")


def record(item):
    d, k = item
    cfg, old = inputs()
    row, keep, prior = timeline(d, k)
    with np.load(path(d, k)) as c:
        np.testing.assert_array_equal(prior, c["prior"])
        np.testing.assert_array_equal(row["p"], c["p"])
        idx, x = c["idx"], c["x"]
    params = cfg["contrast"]
    args = prior, keep, idx, x
    policies = dict(
        initial=predict(*args, params)[0],
        guarded=guarded(*args, params)[0],
        plain=guarded(*args, cfg["plain"])[0],
        fixed=guarded(*args, params, False)[0],
        uncapped=guarded(*args, dict(params, cap=len(prior) + 1))[0],
    )
    result = {}
    for t in TOLERANCES:
        scored = measure(row, keep, dict(parent=prior, **policies), int(t))
        before = apply_moves(scored["before"], scored["parent"])
        if d in old:
            a = old[d][k][t]
            np.testing.assert_array_equal(
                before, apply_moves(np.asarray(a["before"]), np.asarray(a["full"]))
            )
        item = dict(before=before)
        for name, calls in policies.items():
            delta = scored[name] - scored["parent"]
            changed = calls != prior
            if (
                np.any(delta < 0)
                or delta[:, 0].any()
                or np.any(changed & ((prior != 2) | (calls != 1) | ~keep))
            ):
                raise ValueError("Invalid change")
            item[name] = delta[:, 1]
            outside = int(changed.sum() - delta.sum())
            if outside:
                item[name + "_outside"] = outside
        result[t] = item
    return d, k, result


def after(a, moves):
    return apply_moves(a, np.stack([np.zeros_like(moves), moves], axis=-1))


def summarize(rows, mode):
    a = np.stack([r["before"] for r in rows.values()])
    m = np.stack([r[mode] for r in rows.values()])
    b = after(a, m)
    gain = m[:, 1]
    total = int(gain.sum())
    largest = int(gain.max())
    outside = sum(int(r.get(mode + "_outside", 0)) for r in rows.values())
    return dict(
        **performance(b),
        s_as_v=int(b[:, 1, 2].sum()),
        v_as_s=int(b[:, 2, 1].sum()),
        moves=m.sum(0),
        correct=total,
        wrong=int(m.sum() - total) + outside,
        outside=outside,
        helped=int((gain > 0).sum()),
        largest=largest,
        remaining=total - largest,
        regressions=int(regressions(a, b).sum()),
        lost_v=int(m[:, 2].sum()),
    )


def summary(rows):
    a = np.stack([r["before"] for r in rows.values()])
    return dict(
        units=len(a),
        before=dict(
            **performance(a),
            v_true=int(a[:, 2, 2].sum()),
            s_as_v=int(a[:, 1, 2].sum()),
            v_as_s=int(a[:, 2, 1].sum()),
        ),
        **{name: summarize(rows, name) for name in MODES},
    )


def subjects(archive, dbs, links, t):
    result = {}
    for d, ids in dbs.items():
        for k in ids:
            prefix = d if d in ("incartdb", "edb", "svdb", "mitdb") else "af"
            key = prefix + "-" + links.get(d, {}).get(k, k)
            subject = result.setdefault(key, {})
            for name, v in archive[d][k][t].items():
                subject[name] = subject.get(name, 0) + np.asarray(v, dtype=np.int64)
    return result


def report(archive, groups, links):
    cohorts = {
        **groups,
        "svdb": dict(svdb=keys("svdb")),
        "svdb_held": dict(svdb=groups["external"]["svdb"]),
        "af360": {CLUSTERS.name: keys(CLUSTERS.name)},
        "incartdb": {"incartdb": keys("incartdb")},
    }
    by_patient = {
        name: {t: summary(subjects(archive, dbs, links, t)) for t in TOLERANCES}
        for name, dbs in cohorts.items()
    }
    audits = {
        t: summary({(d, k): r[t] for d, items in archive.items() for k, r in items.items()})
        for t in TOLERANCES
    }
    return dict(patients=by_patient, windows=audits)


def rotations(archive, mode="moves"):
    calls = {}
    for fold in read("svc-rotations"):
        moves = fold["moves"] if mode == "moves" else fold["controls"][mode]
        if set(calls) & set(moves) or sorted(moves) != sorted(fold["records"]["external"]):
            raise ValueError("Inconsistent out-of-fold recordings")
        calls.update(moves)
    if sorted(calls) != sorted(keys("svdb")):
        raise ValueError("Incomplete out-of-fold predictions")
    rows = {k: dict(before=archive["svdb"][k]["36"]["before"], rotation=calls[k]) for k in sorted(calls)}
    result = summarize(rows, "rotation")
    # Resample paired recording counts. This conditions on the fitted policies.
    before = np.array([r["before"][1][2] for r in rows.values()])
    gain = np.array([r["rotation"][1] for r in rows.values()])
    ids = np.random.default_rng(42).integers(len(rows), size=(10000, len(rows)))
    denom = before[ids].sum(1)
    reduction = 100 * gain[ids].sum(1)[denom > 0] / denom[denom > 0]
    result["relative_reduction_pct_interval"] = np.quantile(reduction, [0.025, 0.975]).tolist()
    return result


def main():
    cfg, old = inputs()
    if cfg["protocol"] != protocol() or read("pr-summary")["records"] != digest(
        REPORT / "pr-records.json"
    ):
        raise ValueError("Changed comparator or model")
    jobs = [(d, k) for d, items in old.items() for k in items]
    jobs.extend((d, k) for d in (CLUSTERS.name, "incartdb") for k in keys(d))
    archive = {}
    with ProcessPoolExecutor(4) as pool:
        for d, k, r in pool.map(record, jobs, chunksize=4):
            archive.setdefault(d, {})[k] = r
    root = Path(spec("incartdb")["path"])
    links = dict(
        edb=patient_map(keys("edb")),
        incartdb={k: identity(wfdb.rdheader(str(root / k)).comments) for k in keys("incartdb")},
    )
    if len(set(links["incartdb"].values())) != 32:
        raise ValueError("Unexpected INCART group count")
    result = report(archive, cfg["protocol"]["groups"], links)
    file = REPORT / "svc-records.json"
    file.write_text(
        json.dumps(archive, default=lambda v: v.tolist(), allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    hashes = [
        file,
        REPORT / "svc-frozen.json",
        REPORT / "svc-rotations.json",
        Path("src/sv_safety.py"),
        CLUSTERS.manifest,
        Path("configs/incartdb.json"),
    ]
    save(
        REPORT / "svc-summary.json",
        dict(
            **result,
            links=links,
            rotations=rotations(archive),
            rotation_controls={m: rotations(archive, m) for m in ("plain", "fixed")},
            sources={p.as_posix(): digest(p) for p in hashes},
        ),
    )
    for cohort, values in result["patients"].items():
        v = values["36"]
        print(cohort, v["units"], v["before"]["s_as_v"], v["guarded"]["moves"], v["guarded"]["helped"])


if __name__ == "__main__":
    main()
