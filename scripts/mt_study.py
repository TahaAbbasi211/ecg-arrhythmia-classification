"""Score complete recordings with frozen models and archive the union of review queues."""

import argparse
from hashlib import sha256
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from scripts.dro_report import read
from scripts.verify_assets import digest
from src.mt_policy import MODES, NAMES, scores, choose
from src.temporal_fusion import Transformer, features, context, predict
from src.research import REPORT, RUN, save


def load():
    cfg = read("mt-frozen")
    models = []
    for mode in MODES:
        path = REPORT / f"mt-{mode}.npz"
        if sha256(path.read_bytes()).hexdigest() != cfg["models"][mode]["sha256"]:
            raise ValueError("Transformer checkpoint mismatch")
        net = Transformer(mode)
        with np.load(path) as a:
            net.load_state_dict({k: torch.from_numpy(a[k]) for k in net.state_dict()})
            models.append((net, torch.from_numpy(a["mean"]), torch.from_numpy(a["scale"])))
    return cfg, models


def infer(b, x, models):
    vals = features(b, x)
    cache = context(vals, np.zeros(len(b), int))
    ids = np.arange(len(b))
    return np.column_stack([predict(net, cache, ids, mu, sd) for net, mu, sd in models]), vals[:, -10:]


def evaluate(data, cfg, models):
    segment = data["segment"]
    b, x, base, y = [data[k] for k in ("b", "x", "base", "y")]
    if np.any(np.diff(segment) < 0):
        raise ValueError("Noncontiguous segments")
    parts = [infer(b[segment == k], x[segment == k], models) for k in np.unique(segment)]
    s, z = [np.vstack(col) for col in zip(*parts, strict=True)]
    queues = choose(base, s, z, cfg)
    ids = np.unique(np.concatenate(list(queues.values())))
    use = np.isin(base, [0, 2, 4, 6]) & (y != 4)
    ap = {}
    if (y[use] == 3).any():
        for name, c in zip(NAMES, scores(s[use]).T, strict=True):
            ap[name] = average_precision_score(y[use] == 3, c)
    rows = [[int(i), int(base[i]), int(y[i]), s[i], z[i, 3:5]] for i in ids]
    return dict(cm=data["cm"], events=len(y), ap=ap, rows=rows, queues=queues)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=("svdb", "mitdb", "ltdb"))
    torch.set_num_threads(1)
    with threadpool_limits(1):
        cfg, models = load()
        for db in parser.parse_args().sources:
            records = {}
            for key in read("mr-" + db)["groups"]["full"]:
                with np.load(RUN / "mt" / db / (key + ".npz")) as d:
                    records[key] = evaluate(d, cfg, models)
                print(db, key, records[key]["events"], flush=True)
            save(
                REPORT / f"mt-{db}.json", dict(frozen=digest(REPORT / "mt-frozen.json"), records=records)
            )
