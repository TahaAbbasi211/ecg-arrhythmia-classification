"""Run frozen guards on the new recordings and the earlier retrospective cohorts."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ns_evaluate import total
from scripts.verify_assets import digest
from scripts.vf_data import HOURS
from scripts.vf_policy import classify, load
from scripts.vf_score import evaluate
from scripts.vf_train import noise_features
from src.batch import predict
from src.research import REPORT, RUN, save


def score(db, bundle):
    freeze = bundle[0]
    external = freeze["external"]
    if external["dataset"] == db:
        if external["prefixes"] != digest(Path("configs/ltafdb-6h.json")):
            raise ValueError("Changed evaluation prefixes")
        if external["manifest"] != digest(Path("configs/ltafdb.json")) or external["hours"] != HOURS:
            raise ValueError("Changed external cohort")
    file = RUN / f"vf-{db}.npz"
    checks = json.loads((RUN / f"vf-{db}.json").read_text())
    if (
        checks["parent"] != freeze["parent"]
        or checks["sha256"] != hashlib.sha256(file.read_bytes()).hexdigest()
    ):
        raise ValueError("Changed replay")
    with np.load(file) as data:
        p, changes = classify(data["x"], bundle)
        result = evaluate(data["keys"], data["before"], data["unit"], data["y"], p, changes)
        if db == external["dataset"]:
            result["production"] = total(data["raw"])
            result["before_by_record"] = data["before"]
            result["production_by_record"] = data["raw"]
        else:
            old = json.loads((REPORT / "ns-replay.json").read_text())[db]
            for key, source in (("previous", "consensus"), ("previous_strict", "strict")):
                np.testing.assert_array_equal(result["policies"][key]["cm"], old["models"][source]["cm"])
                if (
                    old["models"][source]["by_unit_nsvfq_extra"].keys()
                    != result["policies"][key]["by_unit"].keys()
                ):
                    raise ValueError("Changed comparison units")
                for group, row in result["policies"][key]["by_unit"].items():
                    np.testing.assert_array_equal(
                        row, old["models"][source]["by_unit_nsvfq_extra"][group]
                    )
            result["production"] = total(
                np.array(
                    [
                        v["base-none"]["full"]
                        for v in json.loads((REPORT / f"r-{db}.json").read_text())["by_unit"].values()
                    ]
                )
            )
        result["primary"] = freeze["primary"]
        save(REPORT / f"vf-{db}.json", result)


def noise(bundle):
    freeze, tree, _, _ = bundle
    x = noise_features(freeze["noise_holdout"])
    p = predict(tree, x)[:, :5]
    save(
        REPORT / "vf-noise.json",
        dict(
            source=freeze["noise_holdout"],
            detections=len(p),
            predicted=np.bincount(p.argmax(1), minlength=5),
            eligible_as_N={
                name: int(((p[:, 0] >= a) & (p[:, 2:].sum(1) <= b)).sum())
                for name, (_, a, b) in freeze["settings"].items()
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets", nargs="+", choices=["mitdb", "svdb", "edb", "ltdb", "ltafdb", "noise"]
    )
    with threadpool_limits(1):
        bundle = load()
        for db in parser.parse_args().datasets:
            print(db, flush=True)
            if db == "noise":
                noise(bundle)
            else:
                score(db, bundle)
