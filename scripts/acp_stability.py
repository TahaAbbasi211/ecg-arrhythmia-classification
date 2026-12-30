"""Rebuild the patient clusters from alternating regular anchors for sensitivity analysis."""

import numpy as np
from threadpoolctl import threadpool_limits
from scripts.acp_cache import cache
from scripts.dro_report import read
from scripts.mvr_data import load
from scripts.lpr_audit import labels
from scripts.rsn_metrics import reference
from src.acp import SHAPE, modes
from src.acp_policy import policy
from src.lpr import waves
from src.research import REPORT, save


def check(k):
    with np.load(cache(k)) as data:
        a = dict(data)
    from scripts.lpr_cache import cache as previous

    with np.load(previous(k)) as data:
        b = dict(data)
    p, pred, ix = a["p"], a["pred"], a["query"]
    anchors = (
        b["valid"]
        & b["high"]
        & (b["corr"] > 0.95)
        & (abs(b["left"] - 1) < 0.12)
        & (abs(b["right"] - 1) < 0.12)
        & np.isin(pred, [0, 4])
        & (b["pred"] != 1)
    )
    w, norm = waves(*load(k), p)
    r = labels(p, *reference(k), 36)[ix]
    original = policy(a)[1]["suppress"]
    result = {}
    both = original.copy()
    for key, mask in (
        ("even", anchors & (anchors.cumsum() % 2 == 0)),
        ("odd", anchors & (anchors.cumsum() % 2 == 1)),
    ):
        v = modes(p, w, norm, mask, ix)
        sample = dict(a, **dict(zip(SHAPE, v, strict=True)))
        drop = policy(sample)[1]["suppress"]
        both &= drop
        result[key] = dict(
            anchors=int(mask.sum()),
            withdrawn=np.bincount(r[drop], minlength=6),
            retained=np.bincount(r[drop & original], minlength=6),
        )
    result["both"] = np.bincount(r[both], minlength=6)
    return result


if __name__ == "__main__":
    with threadpool_limits(1):
        rows = read("acp-results")["records"]
        save(
            REPORT / "acp-stability.json",
            {
                name: {k: check(k) for k, r in records.items() if r["abstentions"]}
                for name, records in rows.items()
            },
        )
