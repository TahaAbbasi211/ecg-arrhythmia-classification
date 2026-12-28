"""Report exploratory flags separately from the originally locked LOPO analysis."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scripts.br_report import measure, apply_moves
from scripts.dro_report import read
from scripts.encoder_cache import cache
from scripts.encoder_external import FILE, signal
from scripts.encoder_export import refit, export
from scripts.encoder_lopo import groups
from scripts.pv_cache import cache_file
from scripts.svc_report import summarize, TOLERANCES
from scripts.verify_assets import digest
from src.encoder_exploratory import propose
from src.encoder_rank import revise
from src.research import REPORT, RUN, save


def paired(row, keep, prior, mask, auto):
    out = {}
    for t in TOLERANCES:
        measured = measure(row, keep, dict(parent=prior, proposal=mask, automatic=auto), int(t))
        before = apply_moves(measured["before"], measured["parent"])
        result = dict(before=before)
        for key, pred in (("proposal", mask), ("automatic", auto)):
            delta = measured[key] - measured["parent"]
            result[key] = delta[:, 1]
            result[key + "_outside"] = int((pred != prior).sum() - delta.sum())
        out[t] = result
    return out


@lru_cache(None)
def previous():
    return read("encoder-records")


def historical(item):
    person, items = item
    start = 0
    values = None
    changed = {}
    for d, k in items:
        with np.load(cache(d, k)) as a:
            idx = a["idx"]
            if not len(idx):
                continue
            if values is None:
                with np.load(RUN / f"encoder-fold-{person}.npz") as r:
                    values = r["full"]
            score, margin = values[:, start : start + len(idx)]
            start += len(idx)
            mask = propose(a["x"], score)
            if not mask.any():
                continue
            prior, keep = a["prior"], a["keep"]
            with np.load(cache_file(d, k)) as f:
                row = {key: f[key] for key in ("p", "base", "times", "labels", "y")}
            stats = paired(
                row, keep, prior, revise(prior, keep, idx, mask), revise(prior, keep, idx, margin > 0)
            )
            for t in TOLERANCES:
                np.testing.assert_array_equal(stats[t]["before"], previous()[d][k][t]["before"])
            changed[d + "-" + k] = stats
    if values is not None and values.shape[1] != start:
        raise ValueError("Incomplete patient queue")
    return person, changed


@lru_cache(None)
def bundle():
    import torch
    from scripts.tcp_external import models

    torch.set_num_threads(1)
    return models()


def external(task):
    from scripts.pv_review import LABELS, audit, timing_audit, graph_audit
    from scripts.s_data import references
    from threadpoolctl import threadpool_limits

    name, entry = task
    db, k = name.split("-")
    held = "af-" + k if db == "ltafdb" else name
    # Exclude every prior window of a returning patient, including mining.
    with threadpool_limits(1):
        heads = [dict(trees=export(clf), limits=limits) for clf, limits in refit(held)]
        sig, times, labels = signal(db, k, entry)
        rows = list(timing_audit(sig, 128, list(audit(sig, 128, bundle(), sv=True))))
        rows = list(graph_audit(sig, 128, rows, heads=heads))
    p = np.asarray([r[0] for r in rows], int)
    base = np.asarray([LABELS.index(r[1]) for r in rows], int)
    keep = np.asarray([r[-6] != "EXCLUDED" for r in rows], bool)

    def calls(col):
        return np.array([LABELS.index(r[col]) if keep[i] else base[i] for i, r in enumerate(rows)])

    prior, auto = calls(-6), calls(-1)
    flagged = np.array([r[-2] == 1 for r in rows])
    query = np.array([r[-3] != "" for r in rows])
    y, _ = references(p, times, labels)
    row = dict(p=p, base=base, times=times, labels=labels, y=y)
    result = paired(row, keep, prior, np.where(flagged, 1, prior), auto)
    result.update(candidates=int(query.sum()), remaining=int((query & (y == 1)).sum()), excluded=held)
    print(name, result["candidates"], result["36"]["proposal"], flush=True)
    return name, result


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        tests = dict(pool.map(external, json.loads(FILE.read_text()).items()))
        archive = {k: v for k, v in pool.map(historical, groups().items(), chunksize=5) if v}
    summary = {
        t: {
            key: summarize({k: r[t] for k, r in tests.items()}, key) for key in ("proposal", "automatic")
        }
        for t in TOLERANCES
    }
    paths = [
        FILE,
        Path("scripts/encoder_external.py"),
        Path("scripts/encoder_check.py"),
        Path("scripts/pv_review.py"),
        Path("src/encoder_exploratory.py"),
        REPORT / "encoder-summary.json",
        REPORT / "encoder-folds.json",
    ]
    save(
        REPORT / "encoder-check.json",
        dict(
            external=tests,
            summary=summary,
            exploratory=archive,
            sources={p.as_posix(): digest(p) for p in paths},
        ),
    )
