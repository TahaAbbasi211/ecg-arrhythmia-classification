"""Confirm prematurity against the current rhythm in irregular windows."""

from src.beat_graph import FIELDS
from src.graph_scores import revise


def guarded(prior, keep, idx, x, values, limits):
    calls = revise(prior, keep, idx, x, values, limits)
    f = dict(zip(FIELDS, x[:, 0, 0].T, strict=True))
    veto = (f["irregularity"] > 0.20) & (f["coupling"] >= 0.65 * f["local_rr"])
    calls[idx[veto]] = prior[idx[veto]]
    return calls
