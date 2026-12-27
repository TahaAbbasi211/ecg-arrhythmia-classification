"""Offline, post-review safety check for proposed V to F changes."""

import numpy as np
from scipy.special import expit

GROUPS = ("sparse", "typical", "dense")


def stratum(g):
    count = np.count_nonzero(g["base"] == 2)
    return GROUPS[int(count >= 20) + int(count >= 45)]


def features(g):
    """Use only the original calls and the two pre-review morphology graphs."""
    v = g["base"] == 2
    columns = [g["scores"], g["seed"], np.full(len(v), v.mean())]
    for prefix in ("", "raw_"):
        near = v[g[prefix + "edges"]]
        affinity = g[prefix + "weights"].astype(float)
        for mask in (near, ~near):
            strength = affinity * mask
            columns.extend([mask.sum(1) / 6, strength.sum(1) / 6, strength.max(1, initial=0)])
    return np.column_stack(columns)


def predict(g, model):
    return expit(features(g) @ model["coef"] + model["intercept"])


def adjust(p, matches, conflicts, strength):
    """Shrink the patient vote-agreement fraction toward one for scarce context."""
    return p * (strength + matches) / (strength + matches + conflicts)


def assess(g, nodes, first, second, accepted, model, episode=None):
    """Return scores and vetoes for a single record, optionally batching independent replays."""
    nodes, first, second, accepted = map(np.asarray, (nodes, first, second, accepted))
    if episode is None:
        episode = np.zeros(len(nodes), int)
    v = g["base"][nodes] == 2
    eligible = v & accepted.astype(bool) & (first == 3) & (second == -1)

    def count(mask):
        return np.bincount(episode, weights=mask)[episode] - mask

    matches = count(v & (first == 2))
    positives = count(first == 3)
    conflicts = count(v & ~np.isin(first, (2, 3, 4))) + positives
    prior = predict(g, model)[nodes]
    score = adjust(prior, matches, conflicts, model["strength"])
    group = stratum(g)
    cold = model["cold"]
    empty = (matches + conflicts) == 0
    contextual = np.where(empty, cold["cutoffs"][group], model["cutoffs"][group])
    # Patient evidence may tighten the cold-start rule, never relax it.
    # An independent F vote elsewhere also suspends the veto.
    cutoff = np.where(positives > 0, 1.0, np.maximum(contextual, cold["cutoffs"][group]))
    return dict(
        score=score,
        cutoff=cutoff,
        hold=eligible & (score > cutoff),
        contextual=eligible & (score > contextual),
        witness=eligible & (score > contextual) & (matches > 0) & (conflicts == 0),
        pooled=eligible & (score > np.where(empty, cold["pooled"], model["pooled"])),
        static=eligible & (prior > cold["cutoffs"][group]),
    )
