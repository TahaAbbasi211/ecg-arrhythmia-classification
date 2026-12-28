"""Stress-test the last graph layer by holding out source groups from weight fitting."""

from pathlib import Path
import numpy as np
from scripts.dig_train import train, collect, SEEDS
from scripts.dig_report import settings
from scripts.dig_cache import cache
from scripts.pv_cache import cache_file
from scripts.tg_cache import split
from scripts.br_report import measure, apply_moves
from scripts.svc_report import summarize, TOLERANCES
from scripts.verify_assets import digest
from src.domain_graph import scores, attach
from src.domain_guard import guarded
from src.research import REPORT, save


def evaluate(keys, family, limit):
    out = {}
    for k in keys:
        with np.load(cache("svdb", k)) as a, np.load(cache_file("svdb", k)) as r:
            x = attach(a["x"], a["proto"])
            prior, keep, idx = a["prior"], a["keep"], a["idx"]
            np.testing.assert_array_equal(a["p"], r["p"])
            args = prior, keep, idx, x, scores(x, family), limit
            pred = guarded(*args)[0]
            replay = guarded(*args, stress_veto=False)[0]
            row = {n: r[n] for n in ("p", "base", "times", "labels", "y")}
        out[k] = {}
        for t in TOLERANCES:
            m = measure(row, keep, dict(parent=prior, full=pred, replay=replay), int(t))
            delta = m["full"] - m["parent"]
            original = m["replay"] - m["parent"]
            out[k][t] = dict(
                before=apply_moves(m["before"], m["parent"]),
                full=delta[:, 1],
                full_outside=int((prior != pred).sum() - delta.sum()),
                replay=original[:, 1],
                replay_outside=int((prior != replay).sum() - original.sum()),
            )
    return out


def run(data, exclude, keys, limit):
    subset = ~np.isin(data[2], ["svdb-" + k for k in exclude])
    training = [v[subset] for v in data]
    if set(training[2]) & {"svdb-" + k for k in keys}:
        raise ValueError("SVDB patient overlap")
    family = [train(training, s, "full") for s in SEEDS]
    print(len(keys), len(training[1]), flush=True)
    return dict(
        training=sorted(set(training[2].tolist())),
        tested=keys,
        candidates=len(training[1]),
        records=evaluate(keys, family, limit),
    )


def results(rows):
    return {
        t: {mode: summarize({k: r[t] for k, r in rows.items()}, mode) for mode in ("full", "replay")}
        for t in TOLERANCES
    }


if __name__ == "__main__":
    cfg, _ = settings()
    data = collect(split()["fit"])
    keys = sorted(k for items in split().values() for d, k in items if d == "svdb")
    source = run(data, keys, keys, cfg["limit"])
    # Assign every SVDB ID to exactly one test fold, with no beat-level sampling.
    folds = [run(data, keys[j::3], keys[j::3], cfg["limit"]) for j in range(3)]
    report = dict(
        no_svdb=results(source["records"]),
        crossfit=results({k: v for fold in folds for k, v in fold["records"].items()}),
    )
    paths = [Path("scripts/dig_transfer.py"), Path("src/domain_guard.py"), REPORT / "dig-frozen.json"]
    save(
        REPORT / "dig-transfer.json",
        dict(
            summary=report, source=source, folds=folds, sources={p.as_posix(): digest(p) for p in paths}
        ),
    )
    for mode, s in report.items():
        print(mode, s["36"]["full"]["moves"], s["36"]["full"]["helped"], s["36"]["full"]["wrong"])
