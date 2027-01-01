"""Rebuild residual S calls after the revised AMV decision."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import json
from scripts.amv_cache import load, stamp as upstream
from scripts.amv_confirmation import FILE
from scripts.cpt_cache import load as signal
from scripts.cmr_data import development
from scripts.verify_assets import digest
from src.amv import policy
from src.cmr_features import retrieve
from src.research import RUN

TARGETS = ("p06187", "p01278", "p08734")


def stamp():
    return ":".join(
        [
            upstream(),
            *(
                digest(p)
                for p in (
                    FILE,
                    Path("src/amv.py"),
                    Path("src/cmr_features.py"),
                    Path("scripts/cmr_cache.py"),
                )
            ),
        ]
    )


def build(k):
    d = load(k)
    cfg = json.loads(FILE.read_text())
    (p, pred), details = policy((d["p"], d["pred"]), d["peaks"], d["x"], d["ok"], cfg)
    keep = ~details["active"]
    raw = signal(k)
    np.testing.assert_array_equal(raw["p"], p)
    features, valid = retrieve(raw["x"], float(raw["fs"]), p, pred)
    data = {n: d[n][keep] for n in ("ref36", "ref54", "peaks", "patient")}
    np.testing.assert_array_equal(p[pred == 1], data["peaks"])
    np.savez(
        RUN / f"cmr-{k}.npz",
        **data,
        p=p,
        pred=pred,
        x=np.column_stack([d["x"][keep], features]),
        ok=d["ok"][keep] & valid,
        t=d["t"],
        y=d["y"],
        prior=details["candidate"].any(axis=1)[keep],
        stamp=stamp(),
    )
    return k


def cached(k):
    with np.load(RUN / f"cmr-{k}.npz") as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp() or not (d["patient"] == k).all():
        raise ValueError("Stale feature cache")
    return d


def dataset():
    rows = [cached(k) for k in development()]
    return {
        n: np.concatenate([r[n] for r in rows])
        for n in ("patient", "peaks", "ref36", "ref54", "x", "ok", "prior")
    }


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for i, k in enumerate(pool.map(build, sorted(development(), key=lambda k: k not in TARGETS)), 1):
            if i <= 3 or i % 50 == 0:
                print(i, k, flush=True)
    np.savez(RUN / "cmr-development.npz", **dataset())
