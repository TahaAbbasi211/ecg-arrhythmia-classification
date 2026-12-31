"""Rebuild guarded predictions before extracting QRS evidence without labels."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.msv_cache import file
from scripts.acp_cache import cache
from scripts.dro_report import read
from scripts.rsn_baseline import load
from scripts.verify_assets import digest
from src.research import REPORT, RUN
from src.vq_features import baseline, extract


def previous():
    cfg = read("regime-frozen")
    cfg["limits"] = read("regime-guard")["limits"]
    return cfg


def development():
    return {k: r for g in read("regime-guard-results")["records"].values() for k, r in g.items()}


def stamp():
    return ":".join(
        digest(f)
        for f in (
            Path("src/vq_features.py"),
            Path("scripts/vq_cache.py"),
            REPORT / "regime-frozen.json",
            REPORT / "regime-guard.json",
        )
    )


def path(k):
    return RUN / f"vq-{k}.npz"


def build(k):
    with np.load(cache(k)) as f:
        (p, pred), d = baseline(dict(f), previous())
    with np.load(file(k)) as f:
        extra = extract(*load(k), dict(f), p[pred == 1])
    np.savez(path(k), p=p, pred=pred, stamp=stamp(), **d, **extra)
    return k


def features(k):
    with np.load(path(k)) as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp():
        raise ValueError("Stale QRS cache")
    return (d.pop("p"), d.pop("pred")), d


if __name__ == "__main__":
    keys = [k for k, r in development().items() if r["36"]["adaptive"]["calls"][0]]
    with ProcessPoolExecutor(4) as cpu:
        for i, k in enumerate(cpu.map(build, keys), 1):
            if i % 20 == 0 or i == len(keys):
                print(i, k, flush=True)
