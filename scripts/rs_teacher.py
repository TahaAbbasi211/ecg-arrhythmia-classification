"""Nested patient cross-fitting of a single-scale temporal teacher for distillation."""

from itertools import combinations
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts.mt_train import fit
from scripts.dro_report import read
from src.research import RUN
from src.temporal_fusion import context, predict


def generate():
    data = dict(np.load(RUN / "mt-development.npz"))
    g, f, y = [data[k] for k in ("patients", "fold", "y")]
    groups = read("tcp-frozen")["folds"]
    if set(groups) != set(g) or not np.array_equal(f, [groups[p] for p in g]):
        raise ValueError("Invalid patient split")
    cache = context(data["values"], data["segment"])
    target = np.where(y == 5, 4, y).astype(np.int64)
    inner = np.full((4, len(f)), np.nan, np.float32)
    outer = np.full(len(f), np.nan, np.float32)
    for size in (1, 2):
        for parts in combinations(range(4), size):
            test = np.isin(f, parts)
            tr = np.flatnonzero(~test & (y != 4))
            if set(g[tr]) & set(g[test]):
                raise ValueError("Held patient in teacher training")
            net, mu, sd = fit(cache, target, g, tr, "single", 42)
            for part in parts:
                ids = np.flatnonzero(f == part)
                pred = predict(net, cache, ids, mu, sd)
                if size == 1:
                    outer[ids] = pred
                else:
                    (other,) = set(parts) - {part}
                    inner[other, ids] = pred
            print(parts, len(tr), flush=True)
    np.testing.assert_array_equal(np.isnan(inner), f[None, :] == np.arange(4)[:, None])
    np.testing.assert_allclose(outer, np.load(RUN / "mt-single.npy"), atol=1e-6)
    np.savez(RUN / "rs-teacher.npz", inner=inner, outer=outer)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        generate()
