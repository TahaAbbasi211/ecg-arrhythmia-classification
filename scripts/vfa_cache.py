"""Cache prior decisions without annotations. Validate the original windows against their digests."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts import vfc_evaluate, vft_evaluate, vfm_evaluate, vfr_evaluate
from scripts.verify_assets import digest
from src.datasets import spec
from src.research import REPORT, RUN, save


def prepare(db, mixture, multirate):
    fs = spec(db)["fs"]
    index = json.loads((RUN / f"vft-{db}-index.json").read_text())
    if index["parent"] != mixture[0]["parent"]:
        raise ValueError("Wrong five-class model")
    directory = RUN / "vfa-cache" / db
    directory.mkdir(exist_ok=True, parents=True)
    records = []
    for i, row in enumerate(index["blocks"]):
        file = Path(index["root"]) / row["file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Changed inputs")
        with np.load(file) as b:
            vf, beats, features = b["vf"], b["beats"], b["features"]
            p, ids, _ = vfm_evaluate.infer(vf, beats, features, fs, mixture)
            q, eligible, _ = vfr_evaluate.infer(vf, p["moe"], beats, features, multirate)
        np.testing.assert_array_equal(ids, eligible)
        path = directory / row["file"]
        np.savez(path, previous=q["multirate"], hybrid=p["hybrid"], moe=p["moe"])
        records.append(dict(**row, decisions=hashlib.sha256(path.read_bytes()).hexdigest()))
        if i % 50 == 0:
            print(db, i, flush=True)
    save(
        directory / "index.json", dict(parent=digest(REPORT / "vfr-frozen.json"), fs=fs, blocks=records)
    )
    print(db, "complete", len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        m = vfm_evaluate.load_gate(), vft_evaluate.load()[1], vfc_evaluate.load()[1]
        r = vfr_evaluate.load()
        for db in parser.parse_args().datasets:
            if db not in r[0]["cohorts"]:
                parser.error("Unknown cohort")
            prepare(db, m, r)
