"""Evaluate the frozen probabilities per patient, including a domain calibration control."""

from pathlib import Path
import numpy as np
from scipy.special import expit
from scripts.cpr_cache import cohorts, links
from scripts.mar_calibration import evaluate, SEED, DRAWS
from scripts.piv_cache import cache, person
from scripts.piv_train import infer
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.piv import MODES, features
from src.research import REPORT, save


def run():
    parts = cohorts()
    mapping = links()
    cfg = read("piv-frozen")
    out = {}
    for name, items in dict(
        svdb_test=[r for r in parts["test"] if r[0] == "svdb"],
        ltstdb_all=sum([v for k, v in parts.items() if k.startswith("ltstdb")], []),
    ).items():
        rows = []
        for item in items:
            key = person(item, mapping)
            with np.load(cache(*item)) as file:
                idx = file["idx"]
                if not len(idx):
                    continue
                a = {k: file[k] for k in ("idx", "x", "m", "p", "prob", "keep", "prior")}
                y = file["y"][idx]
            outputs = [infer(a, key, cfg, mode) for mode in MODES]
            _, _, _, h, v = outputs[0]
            global_score = expit(features(a["prob"], h, v, "full") @ cfg["heads"]["full"]["weights"])
            rows.append((y, np.repeat(key, len(idx)), a["prob"], *[z[0] for z in outputs], global_score))
        y, u, *scores = [np.concatenate(col) for col in zip(*rows, strict=True)]
        values = dict(zip(("previous", *MODES, "global"), scores, strict=True))
        out[name] = evaluate(y, u, values)
        if name == "ltstdb_all":
            take = u != "ltstdb-s3077"
            out["ltstdb_without_largest"] = evaluate(
                y[take], u[take], {k: v[take] for k, v in values.items()}
            )
    return out


if __name__ == "__main__":
    files = [
        Path("scripts/piv_calibration.py"),
        Path("scripts/mar_calibration.py"),
        REPORT / "piv-frozen.json",
        REPORT / "piv-summary.json",
    ]
    save(
        REPORT / "piv-calibration.json",
        dict(
            groups=run(),
            seed=SEED,
            draws=DRAWS,
            sources={path.as_posix(): digest(path) for path in files},
        ),
    )
