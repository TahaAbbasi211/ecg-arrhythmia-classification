"""Group splits and local training matrix. Excludes the new validation recordings."""

import numpy as np
from scripts.sme_cache import group, source, development, cache
from scripts.sme_mgh import manifest, FIRST
from scripts.hba_report import cohorts
from src.research import RUN
import json

LOCAL = RUN / "sme-local.npz"


def roles():
    old = source()["protocol"]
    split = {key: list(old[key]) for key in ("fit", "calibration", "risk", "held", "target")}
    first = json.loads(FIRST.read_text())["records"]
    for arm in ("S", "V"):
        names = sorted(group(i) for i in cohorts()["external"] if first[i[1]]["sample"] == arm)
        for j, name in enumerate(names):
            split[("fit", "calibration", "fit", "risk")[j % 4]].append(name)
    split["fresh"] = ["mghdb-" + k for k in manifest()]
    hashes = {v["hashes"]["dat"] for v in manifest().values()}
    if len(hashes) != len(split["fresh"]) or hashes & {v["hashes"]["dat"] for v in first.values()}:
        raise ValueError("Overlapping waveforms")
    names = sum(split.values(), [])
    if len(set(names)) != len(names) or set(names) - set(split["fresh"]) != {
        group(i) for i in development()
    }:
        raise ValueError("Changed patient split")
    return split


def collect():
    cols = {}
    for i in development():
        with np.load(cache(*i)) as f:
            idx = f["idx"]
            if not len(idx):
                continue
            for k in (
                "v",
                "x",
                "mixed",
                "bayes",
                "local",
                "balanced",
                "sd",
                "flat",
                "spread",
                "route",
                "p0",
                "adaptive",
                "support",
                "encoder",
                "rank",
            ):
                cols.setdefault(k, []).append(f[k])
            cols.setdefault("u", []).append(np.repeat(group(i), len(idx)))
            cols.setdefault("r", []).append(np.repeat("/".join(i), len(idx)))
            cols.setdefault("y", []).append(f["y"][idx])
    return {k: np.concatenate(v) for k, v in cols.items()}


if __name__ == "__main__":
    a = collect()
    for key, names in roles().items():
        take = np.isin(a["u"], names)
        print(key, len(names), np.bincount(a["y"][take]))
    np.savez(LOCAL, **a)
