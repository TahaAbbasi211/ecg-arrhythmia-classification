"""Fresh inner training for a bounded adjustment of the original N/S decision."""

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.s_study import development_data
from scripts.train_v3 import DS1
from src.grouped import folds
from src.research import CFG, RUN, fit
from src.s_specialist import context, design, grouped_features, stability, train


def generate(data):
    x, y, g, dx, dy, dg = [data[k] for k in ("x", "y", "g", "dx", "dy", "dg")]
    z = grouped_features(dx, dg, context)
    adjustment = grouped_features(dx, dg, stability)
    f = design("rr_extra", dx, z)

    def evaluate(a, b):
        tr = np.isin(dg, np.unique(g[a]))
        test = np.isin(dg, np.unique(g[b]))
        if (test & tr).any():
            raise ValueError("Overlapping patients")
        p = fit(x[a], y[a]).predict_proba(dx[test]) * CFG["weights"][:3]
        q = np.mean(
            [
                train(name, f[tr], dy[tr]).predict_proba(f[test])[:, 1]
                for name in ("rr_small", "rr_extra")
            ],
            axis=0,
        )
        return test, np.column_stack((p.argmax(1), p[:, 1] / (p[:, 0] + p[:, 1]), q * adjustment[test]))

    outer = np.zeros((len(dy), 3))
    outer_id = np.full(len(dy), -1)
    for i, (a, b) in enumerate(folds(y, g, 4)):
        print("outer", i, np.unique(g[b]), flush=True)
        test, pred = evaluate(a, b)
        outer[test] = pred
        outer_id[test] = i
        inner = np.full_like(outer, np.nan)
        ids = np.full(len(dy), -1)
        for j, (c, d) in enumerate(folds(y[a], g[a], 3)):
            print("inner", i, j, np.unique(g[a[d]]), flush=True)
            valid, out = evaluate(a[c], a[d])
            if (test & valid).any() or np.any(ids[valid] != -1):
                raise ValueError("Overlapping validations")
            ids[valid] = j
            inner[valid] = out
        if not np.array_equal(ids == -1, test) or not np.isfinite(inner[~test]).all():
            raise ValueError("Incomplete inner folds")
        np.savez(RUN / f"s-inner-{i}.npz", pred=inner, fold=ids)
    if (outer_id < 0).any() or set(dg) != set(DS1):
        raise ValueError("Incomplete outer folds")
    np.savez(RUN / "s-outer.npz", pred=outer, fold=outer_id)


if __name__ == "__main__":
    with threadpool_limits(2):
        generate(development_data())
