"""Reproduce the full six-route CMR baseline, including its supplementary decisions."""

import numpy as np
from scripts.cmr_cache import cached
from scripts.pic_data import development
from scripts.dro_report import read
from src.cmr_extension import extend
from src.research import RUN

TARGETS = ("p02307", "p06695")


def residual(k, cfg, extra):
    d = cached(k)
    (p, pred), _ = extend((d["p"], d["pred"]), d["peaks"], d["x"], d["ok"], cfg, extra)
    keep = pred[d["pred"] == 1] == 1
    row = {n: d[n][keep] for n in ("x", "ok", "peaks", "ref36", "ref54", "patient")}
    np.testing.assert_equal(row["peaks"], p[pred == 1])
    return row, (p, pred, d["t"], d["y"])


def dataset():
    cfg, extra = read("cmr-frozen"), read("cmr-extension")
    rows = [residual(k, cfg, extra)[0] for k in development()]
    return {n: np.concatenate([r[n] for r in rows]) for n in rows[0]}


if __name__ == "__main__":
    np.savez(RUN / "pic-preview.npz", **dataset())
