"""Evaluate donor transfer and perturb development evidence without refitting limits."""

from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from scripts.nqr_cache import dataset
from scripts.nqr_donors import donors
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.nqr import evidence
from src.nqr_features import FIELDS
from src.nqr_model import train, project
from src.research import REPORT, save


def sources():
    files = [Path("scripts/nqr_stress.py"), REPORT / "nqr-frozen.json"]
    return {f.as_posix(): digest(f) for f in files}


def evaluate_donors(d):
    people, groups = np.unique(d["patient"], return_inverse=True)
    split = np.random.default_rng(42).permutation(len(people)) % 5
    results = []
    for f in range(5):
        ix = split[groups] == f
        model = train({k: v[~ix] for k, v in d.items()})
        y, patient = d["y"][ix], d["patient"][ix]
        if set(model["patients"]) & set(patient):
            raise ValueError("Donor overlap")
        row = dict(patients=len(set(patient)), counts=np.bincount(y))
        for key in ("full", "unconditioned", "unpenalized"):
            scores = project(d["x"][ix], model[key])
            metrics = []
            for j in (0, 1):
                mask = (y == j) | (y == 2)
                score = scores[:, j]
                auc = roc_auc_score(y[mask] == 2, score[mask])
                centroids = [
                    np.array(
                        [score[(patient == k) & (y == c)].mean() for k in np.unique(patient[y == c])]
                    )
                    for c in (j, 2)
                ]
                spread = np.mean([v.std() for v in centroids])
                gap = abs(centroids[0].mean() - centroids[1].mean())
                metrics.append(dict(auc=auc, patient_spread_over_gap=spread / max(gap, 1e-8)))
            row[key] = metrics
        results.append(row)
    return results


def stress(data, cfg):
    x = data["x"]

    def active(values):
        g, s, _ = evidence(values, data["ok"], cfg["model"]["full"])
        return (g & (s > cfg["limits"])).any(axis=1)

    original = active(x)
    trials = {}
    for name, step in (
        ("flank", 0.003),
        ("near_v", 0.01),
        ("pause", 0.015),
        ("post_error", 0.005),
        ("width_rel", 0.05),
    ):
        for sign in (-1, 1):
            values = x.copy()
            keys = ["prev_shape", "next_shape"] if name == "flank" else [name]
            for k in keys:
                z = values[:, FIELDS.index(k)]
                z += sign * step
                if k in ("prev_shape", "next_shape", "near_v"):
                    z[:] = np.clip(z, -1, 1)
                if k == "pause":
                    values[:, FIELDS.index("cycle")] += sign * step
                    values[:, FIELDS.index("deviation")] = abs(values[:, FIELDS.index("cycle")] - 2)
            use = active(values)
            trials[f"{name}_{sign:+d}"] = dict(
                retained=int((use & original).sum()),
                additional=int((use & ~original).sum()),
                references={t: np.bincount(data[t][use], minlength=6) for t in ("ref36", "ref54")},
            )
    return trials


if __name__ == "__main__":
    cfg = read("nqr-frozen")
    save(
        REPORT / "nqr-stress.json",
        dict(sources=sources(), donors=evaluate_donors(donors()), trials=stress(dataset(), cfg)),
    )
