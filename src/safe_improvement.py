"""Conservative post-review policy improvement with an explicit V/F loss model."""

import numpy as np
from scipy.special import softmax
from src.group_safety import assess, features


def design(g):
    x = features(g)
    t, e, d, s = g["scores"].T.astype(float)
    return np.column_stack((x, t * t, e * e, d * d, t * e, t * d, e * d, t * s))


def counterfactual(prior, likelihood_ratio, f_cost):
    """Expected loss difference, accepting F minus retaining V after one F vote.

    The columns are P(V), P(F) and P(other). An error on other costs
    one unit for retaining an incorrect V, conservatively ignoring the
    false F under the alternative.
    """
    if likelihood_ratio < 1 or f_cost < 1:
        raise ValueError("Invalid stress costs")
    post = prior * np.array([1.0, likelihood_ratio, 1.0])
    post = post / post.sum(-1, keepdims=True)
    return post[..., 0] - f_cost * post[..., 1] - post[..., 2]


def score(g, nodes, first, second, accepted, parent, model, episode=None):
    gs = assess(g, nodes, first, second, accepted, parent, episode)
    nodes, first, second, accepted = map(np.asarray, (nodes, first, second, accepted))
    if episode is None:
        episode = np.zeros(len(nodes), int)
    support = np.bincount(episode, weights=first == 3)[episode]
    eligible = (
        (g["base"][nodes] == 2)
        & (first == 3)
        & (second == -1)
        & accepted.astype(bool)
        & ~gs["hold"]
        & (support == 1)
    )
    prior = softmax(design(g) @ np.asarray(model["coef"]).T + model["intercept"], axis=1)
    gain = counterfactual(prior[nodes], model["ratio"], model["f_cost"])
    return gs, eligible, gain


def improve(g, nodes, first, second, accepted, parent, model, episode=None):
    gs, eligible, gain = score(g, nodes, first, second, accepted, parent, model, episode)
    extra = eligible & (gain > model["threshold"])
    return dict(gs, eligible=eligible, gain=gain, additional=extra, hold=gs["hold"] | extra)
