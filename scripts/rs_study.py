"""Apply frozen residual rankers to complete timelines before matching labels to queries."""

import argparse
from hashlib import sha256
import json
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts.dro_report import read
from scripts.mt_study import load as teachers
from scripts.rs_fetch import FILE_NEW
from scripts.rs_nsr import KEYS
from scripts.verify_assets import digest
from src.mt_policy import MODES as TEACHERS
from src.residual_student import student, design, MODES, predict
from src.temporal_fusion import context, features, predict as score_teacher
from src.residual_policy import queues
from src.research import REPORT, RUN, save


def load():
    cfg = read("rs-frozen")
    if cfg["parent"] != digest(REPORT / "mt-frozen.json"):
        raise ValueError("Changed teacher")
    teacher = teachers()[1][TEACHERS.index("single")]
    models = {}
    for mode in MODES:
        path = REPORT / f"rs-{mode}.npz"
        if sha256(path.read_bytes()).hexdigest() != cfg["models"][mode]:
            raise ValueError("Changed student")
        net = student()
        with np.load(path) as a:
            net.load_state_dict({k: torch.from_numpy(a[k]) for k in net.state_dict()})
            models[mode] = (net, torch.from_numpy(a["mean"]), torch.from_numpy(a["scale"]))
    return cfg, (teacher, models)


def infer(b, x, bundle):
    (net, mu, sd), models = bundle
    values = features(b, x)
    cache = context(values, np.zeros(len(b), int))
    teacher = score_teacher(net, cache, np.arange(len(b)), mu, sd)
    a = torch.from_numpy(design(values))
    scores = [teacher]
    for mode in MODES:
        model, mean, scale = models[mode]
        scores.append(predict(model, a, mean, scale, mode))
    return np.column_stack(scores)


def evaluate(d, cfg, bundle):
    b, x, segment, base = [d[k] for k in ("b", "x", "segment", "base")]
    if np.any(np.diff(segment) < 0):
        raise ValueError("Interleaved segments")
    scores = np.vstack([infer(b[segment == k], x[segment == k], bundle) for k in np.unique(segment)])
    chosen = queues(base, scores, cfg)
    ids = np.unique(np.concatenate(list(chosen.values())))
    y = d["y"]
    return dict(
        events=len(base),
        normal=int((base == 0).sum()),
        cm=d["cm"],
        queues=chosen,
        rows=[[int(i), int(base[i]), int(y[i]), scores[i]] for i in ids],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources", nargs="+", choices=("svdb", "mitdb", "ltdb", "ltafdb", "nsrdb", "nsrdb_trim")
    )
    torch.set_num_threads(1)
    with threadpool_limits(1):
        cfg, bundle = load()
        for db in parser.parse_args().sources:
            keys = (
                KEYS
                if db in ("nsrdb", "nsrdb_trim")
                else json.loads(FILE_NEW.read_text())
                if db == "ltafdb"
                else read("mt-" + db)["records"]
            )
            records = {}
            for key in keys:
                with np.load(RUN / "mt" / db / (key + ".npz")) as d:
                    records[key] = evaluate(d, cfg, bundle)
                print(db, key, records[key]["normal"], flush=True)
            save(
                REPORT / f"rs-{db}.json", dict(frozen=digest(REPORT / "rs-frozen.json"), records=records)
            )
