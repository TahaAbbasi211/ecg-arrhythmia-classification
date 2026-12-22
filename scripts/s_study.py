"""Collect paired patient-held-out development predictions for N/S specialists."""

import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.train_v3 import DS1
from src.grouped import folds
from src.research import CFG, RUN, fit
from src.s_specialist import EXTENDED, MODELS, grouped_features, context, design, train


def development_data():
    with np.load(RUN / "s-development.npz") as archive:
        data = dict(archive)
    patients = json.loads(Path("configs/patients.json").read_text())
    for key in ["g", "dg"]:
        if set(data[key]) != set(DS1) or len({patients[str(i)] for i in data[key]}) != len(DS1):
            raise ValueError("Expected exactly the unique DS1 subjects")
    return data


def collect(data, split, extra=False):
    models = EXTENDED if extra else MODELS
    x, y, g, dx, dy, dg = [data[k] for k in ("x", "y", "g", "dx", "dy", "dg")]
    z = grouped_features(dx, dg, context)
    outputs = {
        key: np.full(len(dy), np.nan)
        for key in (("fold", *models) if extra else ("base", "fold", *models))
    }
    for index, (a, b) in enumerate(split):
        test = np.isin(dg, np.unique(g[b]))
        if set(g[a]) & set(dg[test]) or set(dg[~test]) != set(g[a]):
            raise ValueError("Patient leakage")
        print(index, np.unique(g[b]), flush=True)
        outputs["fold"][test] = index
        if not extra:
            p = fit(x[a], y[a]).predict_proba(dx[test])
            outputs["base"][test] = (p * CFG["weights"][:3]).argmax(1)
        for name in models:
            f = design(name, dx, z)
            m = train(name, f[~test], dy[~test])
            outputs[name][test] = m.predict_proba(f[test])[:, 1]
            print(name, flush=True)
    if not np.isfinite(list(outputs.values())).all():
        raise ValueError("Incomplete OOF")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, choices=[4, 5], default=4)
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    n = args.folds
    with threadpool_limits(2):
        data = development_data()
        outputs = collect(data, folds(data["y"], data["g"], n), args.extra)
        tag = "extra" if args.extra else "oof"
        np.savez(RUN / f"s-{tag}-{n}.npz", **outputs)
