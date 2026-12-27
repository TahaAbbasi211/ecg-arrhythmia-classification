"""Archive patient-local sparse graphs for label-by-label evaluation. No waveform export."""

import json
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.dc_report import COHORTS, DB, SOURCE
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.graph_review import build
from src.research import REPORT, RUN, save


def patient(d, ref):
    from src.temporal_fusion import features

    b, x, segment, base, y = [d[k] for k in ("b", "x", "segment", "base", "y")]
    if np.any(np.diff(segment) < 0) or len(y) != ref["events"]:
        raise ValueError("Invalid timeline")
    np.testing.assert_array_equal(d["cm"], ref["cm"])
    wave = np.vstack([features(b[segment == k], x[segment == k])[:, :32] for k in np.unique(segment)])
    seeds = {k: np.asarray(v) for k, v in ref["pool"].items()}
    np.testing.assert_array_equal(y[seeds["ids"]], ref["answers"])
    graph = build(base, wave, seeds)
    return dict(graph, answers=y[graph["ids"]])


def generate(db):
    from scripts.dc_study import models, single_record

    arrays = {}
    for key, ref in read("dc-" + db)["records"].items():
        if db == DB:
            d = single_record(key, json.loads(SOURCE.read_text())[key], models()[0])
            data = patient(d, ref)
        else:
            with np.load(RUN / "mt" / db / (key + ".npz")) as d:
                data = patient(d, ref)
        arrays.update({key + "_" + k: v for k, v in data.items()})
    file = REPORT / f"gr-{db}.npz"
    np.savez_compressed(file, **arrays)
    print(db, file.stat().st_size, flush=True)
    return dict(sha256=sha256(file.read_bytes()).hexdigest(), parent=digest(REPORT / f"dc-{db}.json"))


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    with threadpool_limits(1):
        save(
            REPORT / "gr-study.json",
            dict(frozen=digest(REPORT / "gr-frozen.json"), cohorts={db: generate(db) for db in COHORTS}),
        )
