"""Audit sensitivity of the recording-wide veto to alternating template anchors."""

import numpy as np
from scripts.dro_report import read
from scripts.mvr_data import load
from scripts.psr_cache import cache
from src.psr import pre_qrs
from src.research import REPORT, save


def audit(k, r):
    with np.load(cache(k)) as data:
        a = dict(data)
    x, fs = load(k)
    anchors = (
        a["high"]
        & (a["corr"] > 0.95)
        & (abs(a["left"] - 1) < 0.12)
        & (abs(a["right"] - 1) < 0.12)
        & (a["pred"] != 1)
        & (a["pred"] != 2)
        & a["valid"]
    )
    if anchors.sum() != r["anchors"]:
        raise ValueError("Inconsistent anchor count")
    rows = {}
    for name, mask in (
        ("all", anchors),
        ("even", anchors & (anchors.cumsum() % 2 == 0)),
        ("odd", anchors & (anchors.cumsum() % 2 == 1)),
    ):
        template = pre_qrs(x, fs, a["p"], mask)
        # Compare coherence only. The minimum size for each half template is 30.
        rows[name] = dict(n=template["anchors"], coherence=template["coherence"])
    np.testing.assert_allclose(rows["all"]["coherence"], r["coherence"], atol=1e-6)
    return rows


if __name__ == "__main__":
    groups = read("psr-results")["records"]
    groups["challenge"] = read("psr-challenge")["records"]
    result = {
        name: {k: audit(k, r) for k, r in rows.items() if r["unstable"] and r["anchors"] >= 60}
        for name, rows in groups.items()
    }
    save(REPORT / "psr-stability.json", result)
