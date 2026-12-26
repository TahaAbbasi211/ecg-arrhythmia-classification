"""Train patient-disjoint meta-learning, supervised and influence controls."""

import argparse
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from scripts.dro_train import core, source
from scripts.dro_data import CACHE, sha
from src.shot_encoder import train, restore, embed
from src.research import REPORT, RUN, save

CONFIG = dict(
    meta={}, replicate=dict(seed=73), supervised=dict(meta=False), exclude={}, exclude73=dict(seed=73)
)


def fit(name, d, x, data, extra):
    removed = name.startswith("exclude")
    keep = (d["id"] != "mitdb-208") if removed else np.ones(len(x), bool)
    rows = []
    z = np.full((len(x), 32), np.nan, np.float32)
    for part in [0, 1, 2, 3, None]:
        test = (d["fold"] == part) if part is not None else np.zeros(len(x), bool)
        tr = keep & ~test & data["valid"] & (d["y"] != 4)
        a, b, p = [
            np.concatenate([v, w]) for v, w in zip((x[tr], d["y"][tr], d["id"][tr]), extra, strict=True)
        ]
        if set(p) & set(d["id"][test]) or (removed and "mitdb-208" in p):
            raise ValueError("Training overlap")
        state, log = train(a, b, p, **CONFIG[name])
        net = restore(state)
        row = dict(fold=part, train=np.unique(p), test=np.unique(d["id"][test]), **log)
        if part is not None:
            z[test] = embed(net, state, x[test])
        else:
            file = RUN / f"shot-{name}.pt"
            torch.save(state, file)
            saved = torch.load(file, map_location="cpu", weights_only=True)
            np.testing.assert_array_equal(
                embed(net, state, x[:4096]), embed(restore(saved), saved, x[:4096])
            )
            row["sha256"] = sha(file)
        rows.append(row)
        print(name, part, len(log["tasks"]), log["loss"][-1], flush=True)
    if not np.isfinite(z).all():
        raise ValueError("Missing out-of-fold predictions")
    np.save(CACHE / f"shot-{name}.npy", z)
    save(
        REPORT / f"shot-{name}.json",
        dict(options=CONFIG[name], folds=rows, torch=str(torch.__version__)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=CONFIG)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1):
        d, x, data = core()
        extra = source()
        for name in parser.parse_args().models:
            fit(name, d, x, data, extra)
