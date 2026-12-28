"""Rotate the SVDB subjects through four held-out folds. Keep the other sources fixed."""

from copy import deepcopy
import json
import numpy as np
from scripts.dro_report import read
from scripts.pv_cache import cache_file
from scripts.qv_cache import keys
from scripts.svc_cache import path
from scripts.svc_train import groups, collect, train, select_policy, protocol, SEEDS
from scripts.verify_assets import digest
from src.sv_safety import guarded
from src.research import REPORT


def fold(i):
    if i not in range(4):
        raise ValueError("Invalid fold")
    parts = deepcopy(groups())
    names = ("external", "fit", "fit", "calibrate")
    for g in parts:
        parts[g]["svdb"] = []
    for j, key in enumerate(sorted(keys("svdb"))):
        parts[names[(j - i) % 4]]["svdb"].append(key)
    return parts


def run(i, cfg):
    parts = fold(i)
    if i == 3:
        if parts != groups():
            raise ValueError("Original fold changed")
        policy = cfg["contrast"]
        plain = cfg["plain"]
    else:
        sets = [collect(parts[g]) for g in ("fit", "calibrate")]
        models = [train(sets[0], seed) for seed in SEEDS]
        policy = select_policy(models, sets)
        plain = select_policy([train(sets[0], seed, False) for seed in SEEDS], sets)
    calls = {}
    controls = {"plain": {}, "fixed": {}}
    for key in parts["external"]["svdb"]:
        with np.load(path("svdb", key)) as c, np.load(cache_file("svdb", key)) as r:
            p = c["prior"]
            np.testing.assert_array_equal(c["p"], r["p"])
            args = p, np.ones(len(p), bool), c["idx"], c["x"]
            for dest, params, adaptive in (
                (calls, policy, True),
                (controls["plain"], plain, True),
                (controls["fixed"], policy, False),
            ):
                pred, _ = guarded(*args, params, adaptive)
                dest[key] = np.bincount(r["y"][p != pred], minlength=6)
    print(
        i, policy["limit"], sum(calls.values()), sum(int(v[1] > 0) for v in calls.values()), flush=True
    )
    # Parameters of the original model are already archived. Retain the weights
    # of the three diagnostic rotations for reproducible out-of-fold inference.
    return dict(
        records={k: g["svdb"] for k, g in parts.items()},
        moves=calls,
        controls=controls,
        plain={k: v for k, v in plain.items() if k != "models" or i != 3},
        params={k: v for k, v in policy.items() if k != "models" or i != 3},
    )


if __name__ == "__main__":
    cfg = read("svc-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed inputs")
    results = [run(i, cfg) for i in range(4)]
    out = REPORT / "svc-rotations.json"
    out.write_text(
        json.dumps(results, default=lambda v: v.tolist(), allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print(digest(out))
