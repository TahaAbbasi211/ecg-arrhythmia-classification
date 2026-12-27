"""Sequential DR on randomized mixtures of deterministic review trajectories."""

import numpy as np


def logging_probabilities(actions, weights):
    """Marginalize the hidden arm over policies compatible with the observed prefix."""
    if (
        set(actions) != set(weights)
        or min(weights.values()) <= 0
        or not np.isclose(sum(weights.values()), 1)
    ):
        raise ValueError("Invalid logging mixture")
    logged = {}
    for arm, trace in actions.items():
        active = set(actions)
        probabilities = []
        for t, action in enumerate([*trace, None]):
            same = {m for m in active if (actions[m][t] if t < len(actions[m]) else None) == action}
            probabilities.append(
                sum(weights[m] for m in sorted(same)) / sum(weights[m] for m in sorted(active))
            )
            active = same
        logged[arm] = probabilities
    return logged


def estimate(target, values, observed, rewards, propensities):
    """One trajectory contribution. The final explicit stop action has zero value."""
    if (
        len(observed) != len(rewards)
        or len(target) != len(values)
        or len(propensities) != len(observed) + 1
    ):
        raise ValueError("Invalid trajectory length")
    if not all(0 < p <= 1 for p in propensities):
        raise ValueError("Invalid propensity")
    v = np.vstack((np.asarray(values, float).reshape(-1, 3), np.zeros(3)))
    dr = v[0].copy()
    ips = np.zeros(3)
    weight = 1.0
    for t, (expected, actual) in enumerate(zip(target, observed, strict=False)):
        if expected != actual:
            break
        weight /= propensities[t]
        reward = np.asarray(rewards[t], float)
        ips += weight * reward
        dr += weight * (reward + v[t + 1] - v[t])
    return np.array([dr, ips])


def audit(logs, weights, draws):
    """Compare randomized estimates with exact direct replay on this fixed cohort."""
    actions = {m: data["actions"] for m, data in logs.items()}
    prop = logging_probabilities(actions, weights)
    for m in logs:
        logs[m]["propensity"] = prop[m]
    result = {}
    for target, data in logs.items():
        values = {
            m: estimate(actions[target], data["values"], actions[m], log["rewards"], prop[m])
            for m, log in logs.items()
        }
        direct = np.asarray(data["rewards"]).reshape(-1, 3).sum(0)
        exact = sum(weights[m] * v for m, v in values.items())
        np.testing.assert_allclose(exact, np.tile(direct, (2, 1)), atol=1e-8)
        samples = np.array([values[k] for k in draws])
        result[target] = dict(
            direct=direct.tolist(),
            expected=exact.tolist(),
            sample=samples.mean(0).tolist(),
            se=(samples.std(0, ddof=1) / np.sqrt(len(draws))).tolist(),
            max_weight=float(1 / np.prod(prop[target])),
        )
    return dict(logs=logs, draws=draws, estimates=result)
