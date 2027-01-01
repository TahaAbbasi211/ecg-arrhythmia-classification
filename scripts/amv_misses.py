"""Describe the missed V cases without changing eligibility or any decision."""

from scripts.amv_cache import load, TARGETS
from scripts.dro_report import read
from src.amv import evidence
from src.nqr_features import FIELDS
from src.research import REPORT, save
import numpy as np


def describe(k, row):
    data = load(k)
    candidates, _, _ = evidence(data["x"], data["ok"])
    rejected = (data["ref36"] == 2) & ~candidates.any(axis=1)
    coverage = row["36"]["coverage"]
    if rejected.sum() != coverage["missed"] - coverage["proposed"]:
        raise ValueError("Inconsistent missed cases")
    valid = rejected & data["ok"]
    info = dict(excluded=rejected.sum(), valid=valid.sum())
    if not valid.any():
        return info
    d = dict(zip(FIELDS, data["x"][valid].T, strict=True))
    info.update(
        weak_v=(d["near_v"] <= 0.86).sum(),
        weak_flank=(np.minimum(d["prev_shape"], d["next_shape"]) <= 0.80).sum(),
        between_shape_limits=((d["qrs"] >= 0.90) & (d["qrs"] <= 0.925)).sum(),
        medians={n: np.median(d[n]) for n in ("qrs", "near_v", "width", "energy_rel", "echo", "noise")},
    )
    return info


if __name__ == "__main__":
    groups = read("amv-final")["records"]
    cases = {k: groups["development"][k] for k in TARGETS}
    cases.update({k: r for k, r in groups["confirmation"].items() if r["36"]["coverage"]["missed"]})
    save(REPORT / "amv-misses.json", {k: describe(k, r) for k, r in cases.items()})
