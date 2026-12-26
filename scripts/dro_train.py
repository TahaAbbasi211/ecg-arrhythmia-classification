"""Train two independent seeds, ablations and source exclusion checks on fixed patient folds."""

import argparse
import json
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch
from scripts.dro_data import CACHE, sha, encode
from scripts.mlf_freeze import development
from scripts.mlf_train import prepare
from src.group_dro import train, restore, predict
from src.mlf_policy import decisions
from src.research import REPORT, RUN, save

CONFIG = dict(
    full={},
    replicate=dict(seed=73),
    erm=dict(dro=False),
    unclustered=dict(cluster=False),
    original=dict(extra=False),
    exclude={},
    exclude73=dict(seed=73),
    exclude_plain=dict(cluster=False),
)


def blocks(db):
    folder = CACHE / db
    for row in json.loads((folder / "index.json").read_text()):
        path = folder / row["file"]
        if sha(path) != row["sha256"]:
            raise ValueError("Cache mismatch")
        with np.load(path) as a:
            yield row, dict(a)


def source():
    xs, ys, patients = [], [], []
    for row, b in blocks("sddb"):
        use = b["valid"] & (b["y"] != 4)
        xs.append(b["x"][use])
        ys.append(b["y"][use])
        patients.append(np.repeat("sddb-" + row["patient"], use.sum()))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(patients)


def core():
    d, args = development()
    cfg = json.loads((REPORT / "mlf-frozen.json").read_text())
    masks, low = decisions(*args, cfg["rule"], 360, d["rec"])
    prior = np.where(masks["fusion"], 3, args[0])
    x = encode(*prepare(d))
    return d, x, dict(prior=prior, valid=args[1], low=low, density=args[3])


def fit(name, d, x, data, additional):
    options = CONFIG[name].copy()
    extra = options.pop("extra", True)
    drop = name.startswith("exclude")
    subjects = d["id"]
    y = d["y"]
    keep = (subjects != "mitdb-208") if drop else np.ones(len(y), bool)
    scores = np.full(len(y), np.nan, np.float32)
    rows = []
    for part in [0, 1, 2, 3, None]:
        test = (d["fold"] == part) & keep if part is not None else np.zeros(len(y), bool)
        tr = keep & ~test & data["valid"] & (y != 4)
        a, b, p = x[tr], y[tr], subjects[tr]
        if extra:
            a, b, p = [np.concatenate([v, w]) for v, w in zip((a, b, p), additional, strict=True)]
        if set(subjects[test]) & set(p) or (drop and "mitdb-208" in p):
            raise ValueError("Patient leakage")
        state = train(a, b, p, **options)
        net = restore(state)
        row = dict(
            fold=part,
            train=np.unique(p),
            test=np.unique(subjects[test]),
            counts=np.bincount(b, minlength=6),
            F_patients=np.unique(p[b == 3]),
            clusters=state["sizes"],
            history=state["history"],
        )
        if part is None:
            path = RUN / f"dro-{name}.pt"
            torch.save(state, path)
            saved = torch.load(path, weights_only=True, map_location="cpu")
            np.testing.assert_array_equal(
                predict(net, state, x[:4096]), predict(restore(saved), saved, x[:4096])
            )
            row["sha256"] = sha(path)
        else:
            scores[test] = predict(net, state, x[test])
        rows.append(row)
        print(name, part, len(p), len(row["F_patients"]), flush=True)
    if not np.isfinite(scores[keep]).all():
        raise ValueError("Incomplete OOF predictions")
    valid = keep & (data["prior"] == 0) & data["valid"] & (y != 4)
    ap = average_precision_score(y[valid] == 3, scores[valid])
    np.save(RUN / f"dro-{name}.npy", scores)
    save(
        REPORT / f"dro-{name}.json",
        dict(torch=str(torch.__version__), options=CONFIG[name], folds=rows, AP=ap),
    )
    print(name, ap, flush=True)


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
