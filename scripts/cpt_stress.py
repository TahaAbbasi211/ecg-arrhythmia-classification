"""Evaluate donor-disjoint transfer and stress development gates without refitting."""

from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.special import expit
from scripts.cpt_inputs import dataset
from scripts.cpt_donors import donors
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.cpt import variants, evidence
from src.cpt_transfer import transfer
from src.research import REPORT, save


def sources():
    files = [Path("scripts/cpt_stress.py"), REPORT / "cpt-frozen.json"]
    return {f.as_posix(): digest(f) for f in files}


def donor_evaluation(data, model):
    people, groups = np.unique(data["patient"], return_inverse=True)
    np.testing.assert_equal(people, model["patients"])
    split = np.random.default_rng(42).permutation(len(people)) % 5
    results = []
    for fold, m in enumerate(model["models"]):
        ix = split[groups] == fold
        x = np.clip((data["x"][ix] - m["center"]) / m["scale"], -4, 4)
        w = np.asarray(m["coef"])
        votes = expit(x @ w[:, 1:].T + w[:, 0])
        y = data["y"][ix]
        row = dict(patients=int((split == fold).sum()), counts=np.bincount(y))
        for key, j in (("shape", 0), ("joint", 1)):
            sv = y > 0
            row[key] = dict(
                all=roc_auc_score(y == 2, votes[:, j]), sv=roc_auc_score(y[sv] == 2, votes[sv, j])
            )
        results.append(row)
    return results


def stress(data, cfg):
    d = transfer(data["features"], data["ok"], cfg["model"])

    def active(row):
        g, s = evidence(row)
        return (g & (s > cfg["limits"])).any(axis=1)

    original = active(d)
    trials = dict(variants(d))
    for sign in (-1, 1):
        # A joint move outside the calibration envelope. The RR sum is unchanged.
        trials[f"combined_{sign:+d}"] = dict(
            d,
            early_rr=d["early_rr"] - sign * 0.015,
            late_rr=d["late_rr"] + sign * 0.015,
            tail_power=np.maximum(d["tail_power"] + sign * 0.006, 0),
            relative_span=d["relative_span"] + sign * 0.04,
            slope_delta=np.maximum(d["slope_delta"] - sign * 0.025, 0),
        )
    out = {}
    for name, row in trials.items():
        use = active(row)
        out[name] = dict(
            retained=int((use & original).sum()),
            additional=int((use & ~original).sum()),
            references={t: np.bincount(data[t][use], minlength=6) for t in ("ref36", "ref54")},
        )
    return out


if __name__ == "__main__":
    cfg = read("cpt-frozen")
    save(
        REPORT / "cpt-stress.json",
        dict(
            sources=sources(),
            donors=donor_evaluation(donors(), cfg["model"]),
            trials=stress(dataset(), cfg),
        ),
    )
