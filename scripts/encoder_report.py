"""Evaluate the locked LOPO decisions and separate simulated review queues."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dig_cache import MANIFESTS
from scripts.dro_report import read
from scripts.encoder_cache import cache
from scripts.encoder_lopo import MODES, groups, protocol
from scripts.pv_cache import cache_file
from scripts.pv_report import performance
from scripts.svc_report import after, summarize, TOLERANCES
from scripts.tg_ltstdb import DB, FILE
from scripts.tg_report import groups as cohorts, unit, write
from scripts.verify_assets import digest
from src.encoder_rank import rank, revise
from src.research import REPORT, RUN, save


@lru_cache(None)
def settings():
    return read("dig-records"), read("encoder-folds")


def selections(values, budgets):
    selected = {}
    selected["consensus"] = np.min([values[m][0] for m in MODES], axis=0) > 0.75
    selected["score75"] = values["full"][0] > 0.75
    for mode in MODES:
        score, margin = values[mode]
        selected[mode] = margin > 0
        for budget in budgets:
            choose = np.zeros(len(score), bool)
            choose[rank(score, budget)] = True
            selected[f"{mode}_{budget}"] = choose
    return selected


def patient(task):
    name, items = task
    parent, cfg = settings()
    records = []
    total = 0
    for d, k in items:
        with np.load(cache(d, k)) as a:
            p, prior, keep, idx = [a[key] for key in ("p", "prior", "keep", "idx")]
        total += len(idx)
        records.append((d, k, p, prior, keep, idx))
    if total:
        if name not in cfg["folds"]:
            raise ValueError("Missing validation fold")
        with np.load(RUN / f"encoder-fold-{name}.npz") as r:
            values = {m: r[m] for m in MODES}
        if any(v.shape != (2, total) or not np.isfinite(v).all() for v in values.values()):
            raise ValueError("Invalid patient scores")
    else:
        values = {m: np.empty((2, 0)) for m in MODES}
    chosen = selections(values, cfg["protocol"]["budgets"])
    start = 0
    results = []
    for d, k, p, prior, keep, idx in records:
        sl = slice(start, start + len(idx))
        start = sl.stop
        policies = {mode: revise(prior, keep, idx, v[sl]) for mode, v in chosen.items()}
        with np.load(cache_file(d, k)) as r:
            row = {key: r[key] for key in ("p", "base", "times", "labels", "y")}
        np.testing.assert_array_equal(p, row["p"])
        # Only the simulation below uses reference outcomes, after queue selection.
        confirmed = chosen["full_10"][sl] & (row["y"][idx] == 1)
        policies["confirmed10"] = revise(prior, keep, idx, confirmed)
        out = {}
        for t in TOLERANCES:
            measured = measure(row, keep, dict(parent=prior, **policies), int(t))
            before = apply_moves(measured["before"], measured["parent"])
            old = parent[d][k][t]
            np.testing.assert_array_equal(
                before, after(np.asarray(old["before"]), np.asarray(old["full"]))
            )
            result = dict(before=before, candidates=len(idx))
            for mode, calls in policies.items():
                delta = measured[mode] - measured["parent"]
                if (delta < 0).any() or delta[:, 0].any():
                    raise ValueError("Unexpected override")
                result[mode] = delta[:, 1]
                outside = int((calls != prior).sum() - delta.sum())
                if outside:
                    result[mode + "_outside"] = outside
            out[t] = result
        results.append((d, k, out))
    return results


def summary(archive, items, t, links, budgets):
    rows = {(d, k): archive[d][k][t] for d, k in items}
    pooled = {}
    for (d, k), r in rows.items():
        dest = pooled.setdefault(unit(DB if d in MANIFESTS else d, k, links), {})
        for name, value in r.items():
            dest[name] = dest.get(name, 0) + np.asarray(value, dtype=np.int64)
    a = np.stack([r["before"] for r in rows.values()])
    out = dict(
        windows=len(rows),
        subjects=len(pooled),
        candidates=sum(r["candidates"] for r in rows.values()),
        with_candidates=sum(int(r["candidates"] > 0) for r in pooled.values()),
        before=dict(**performance(a), v_true=int(a[:, 2, 2].sum()), s_as_v=int(a[:, 1, 2].sum())),
    )
    for mode in (*MODES, "consensus", "score75", "confirmed10"):
        stats = summarize(pooled, mode)
        stats["window_regressions"] = summarize(rows, mode)["regressions"]
        out[mode] = stats
    queues = {}
    for mode in MODES:
        queues[mode] = {}
        for budget in budgets:
            key = f"{mode}_{budget}"
            moves = np.stack([r[key] for r in pooled.values()])
            reviewed = int(moves.sum()) + sum(int(r.get(key + "_outside", 0)) for r in pooled.values())
            gain = moves[:, 1]
            queues[mode][str(budget)] = dict(
                reviewed=reviewed,
                hits=int(gain.sum()),
                patients=int((gain > 0).sum()),
                largest=int(gain.max()),
                counts=moves.sum(0),
            )
    return dict(**out, queues=queues)


def report(archive, budgets):
    records = json.loads(FILE.read_text())
    links = read("svc-summary")["links"]
    links[DB] = {k: r["patient"] for k, r in records.items()}
    parts = cohorts(records, links)
    parts["ltstdb_all"] = parts[DB].copy()
    for d, path in MANIFESTS.items():
        if d != DB:
            parts[d] = [(d, k) for k in json.loads(path.read_text())]
            parts["ltstdb_all"] += parts[d]
            parts["all_windows"] += parts[d]
    if sorted((d, k) for d, rows in archive.items() for k in rows) != sorted(parts["all_windows"]):
        raise ValueError("Incomplete LOPO evaluation")
    return {
        name: {t: summary(archive, items, t, links, budgets) for t in TOLERANCES}
        for name, items in parts.items()
    }


if __name__ == "__main__":
    cfg = read("encoder-folds")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed LOPO protocol")
    archive = {}
    with ProcessPoolExecutor(4) as pool:
        for rows in pool.map(patient, groups().items(), chunksize=4):
            for d, k, row in rows:
                archive.setdefault(d, {})[k] = row
    result = report(archive, cfg["protocol"]["budgets"])
    out = REPORT / "encoder-records.json"
    write(out, archive)
    paths = [
        out,
        REPORT / "encoder-folds.json",
        Path("scripts/encoder_report.py"),
        Path("scripts/br_report.py"),
        Path("scripts/svc_report.py"),
        Path("scripts/tg_report.py"),
    ]
    save(
        REPORT / "encoder-summary.json",
        dict(groups=result, sources={p.as_posix(): digest(p) for p in paths}),
    )
    for name, r in result.items():
        a = r["36"]
        print(name, a["full"]["moves"], a["full"]["wrong"], a["queues"]["full"]["10"]["hits"])
