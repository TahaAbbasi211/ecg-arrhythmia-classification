"""Calibrate against adversarial patient mixtures on previous study participants only."""

from pathlib import Path
import numpy as np
from scripts.acp_cache import cache
from scripts.dro_report import read
from scripts.lpr_audit import labels
from scripts.rsn_metrics import reference
from scripts.verify_assets import digest
from src.hvr import cutoff, observations, MIN_CALLS
from src.research import REPORT, save

TARGETS = ("p10915", "p10602")


def development():
    groups = read("ace-guard")["records"]
    rows = {k: v for group in groups.values() for k, v in group.items()}
    if len(rows) != sum(map(len, groups.values())):
        raise ValueError("Repeated development patient")
    return rows


def sources():
    paths = [
        Path("src/hvr.py"),
        Path("scripts/hvr_calibrate.py"),
        Path("src/ace_guard.py"),
        Path("src/ace.py"),
        REPORT / "ace-guard.json",
        REPORT / "ace-frozen.json",
    ]
    return {p.as_posix(): digest(p) for p in paths}


def calibrate(rows):
    maxima = {}
    unknown = {}
    for k, (d, y) in rows.items():
        # Unscored beats are reported separately and included in the pessimistic scenario.
        for dest, invalid in ((maxima, (y != 0) & (y != 4)), (unknown, y == 4)):
            mask = d["eligible"] & invalid.any(axis=0)
            if mask.any():
                dest[k] = float(d["upper"][mask].max())
    limit = cutoff(list(maxima.values()))
    pessimistic = cutoff([*maxima.values(), *unknown.values()])
    omitted = {k: cutoff([v for j, v in maxima.items() if j != k]) for k in maxima}
    return dict(limit=limit, maxima=maxima, unknown=unknown, pessimistic=pessimistic, omitted=omitted)


def collect(previous):
    for k, r in development().items():
        if k in TARGETS or r["36"]["adaptive"]["calls"][0] < MIN_CALLS:
            continue
        with np.load(cache(k)) as f:
            (p, pred), d = observations(dict(f), previous)
        if d["eligible"].any():
            t, y = reference(k)
            truth = np.stack([labels(p, t, y, tol)[pred == 1] for tol in (36, 54)])
            yield k, (d, truth)


if __name__ == "__main__":
    previous = read("ace-frozen")
    rows = dict(collect(previous))
    cfg = calibrate(rows)
    print(len(rows), cfg)
    save(
        REPORT / "hvr-frozen.json",
        dict(sources=sources(), previous=previous, patients=list(rows), **cfg),
    )
