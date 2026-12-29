"""Estimate source prevalence and require no observed wrong moves in development."""

import json
from pathlib import Path
import numpy as np
from scripts.lsb_cache import LOCAL, group, items, source, third, fourth
from scripts.lsb_mgh import FILE, FIRST, manifest
from scripts.sme_mgh import FILE as SECOND
from scripts.ccm_mgh import FILE as THIRD
from scripts.ccm_repeat import FILE as FOURTH
from scripts.lsb_stdb import FILE as ST, items as controls
from scripts.verify_assets import digest
from src.sme import weights
from src.lsb import evaluate
from src.research import REPORT, save


def protocol():
    roles = {k: v for k, v in source()["protocol"].items() if k not in ("sources", "fresh")}
    roles.update(
        third=list(map(group, third())),
        fourth=list(map(group, fourth())),
        controls=["stdb-" + k for d, k in controls()],
        fresh=["mghdb-" + k for k in manifest()],
    )
    people = sum(roles.values(), [])
    if len(people) != len(set(people)) or set(people) - set(roles["fresh"] + roles["controls"]) != {
        group(i) for i in items()
    }:
        raise ValueError("Overlapping roles")
    old = {
        r["hashes"]["dat"]
        for file in (FIRST, SECOND, THIRD, FOURTH)
        for r in json.loads(file.read_text())["records"].values()
    }
    hashes = [r["hashes"]["dat"] for r in manifest().values()]
    st = json.loads(ST.read_text())["stdb"]
    hashes.extend(st[k]["dat"] for d, k in controls())
    if set(hashes) & old or len(set(hashes)) != len(hashes):
        raise ValueError("Overlapping waveforms")
    paths = [
        FILE,
        FIRST,
        SECOND,
        THIRD,
        FOURTH,
        ST,
        REPORT / "ccm-frozen.json",
        REPORT / "ccm-followup-records.json",
        *map(
            Path,
            [
                "src/ccm_guard.py",
                "src/ccm.py",
                "src/ccm_policy.py",
                "src/lsb.py",
                "scripts/lsb_cache.py",
                "scripts/lsb_train.py",
                "scripts/lsb_mgh.py",
                "scripts/lsb_stdb.py",
            ],
        ),
    ]
    return dict(**roles, sources={path.as_posix(): digest(path) for path in paths})


def train(a):
    split = protocol()
    u = a["u"]
    fit = np.isin(u, split["fit"] + split["calibration"])
    counts = np.bincount(a["y"][fit], weights=weights(u[fit]), minlength=6)
    cfg = dict(protocol=split, source=counts / counts.sum(), strength=32.0, beta=16.0, limit=0.0)
    dev = fit | np.isin(u, split["risk"])
    index = {}
    for i in np.flatnonzero(dev):
        index.setdefault(a["window"][i], []).append(i)
    moves = np.zeros(len(u), bool)
    for ids in index.values():
        n = len(ids)
        rec = {k: a[k][ids] for k in ("v", "prob", "x", "bank", "conflict")}
        rec.update(prior=np.full(n, 2), keep=np.ones(n, bool), idx=np.arange(n))
        moves[ids] = evaluate(rec, cfg)[0]["full"] == 1
    if (a["y"][moves] != 1).any():
        raise ValueError("Unsafe development changes")
    cfg["development"] = {
        k: int(np.sum(moves & np.isin(u, split[k]))) for k in ("fit", "calibration", "risk")
    }
    return cfg


if __name__ == "__main__":
    with np.load(LOCAL) as f:
        model = train(dict(f))
    print(model["development"], model["source"])
    save(REPORT / "lsb-frozen.json", model)
