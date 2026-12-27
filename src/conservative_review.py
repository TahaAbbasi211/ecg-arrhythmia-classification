"""Conservative stopping and risk allocation on top of the Economy bandit."""

import numpy as np
from src.bandit_review import offers, features, schedule

MODES = ("economy", "conservative", "strict", "compact", "tail", "no_guard", "no_priority", "no_margin")


EXPLORATORY = ("redundant",)


def context(g, x, i, priority, history):
    labels = [y for _, y in history]
    n = len(labels)
    hits = labels.count(3)
    conflict = any(g["base"][j] in (0, 2) and y in (0, 2) and g["base"][j] != y for j, y in history)
    return np.r_[
        x[i],
        1,
        priority,
        n / 6,
        hits / max(1, n),
        float(not hits),
        float(conflict),
        float(4 in labels),
        float(any(g["base"][j] == 6 for j, _ in history)),
        float(g["ids"][-1] >= 20000),
        float(n >= 2 and len(set(labels)) == 1),
    ]


def training_trace(g, y, parent):
    """Learn remaining value and current F yield on a development patient's full queue."""
    stream = offers(g, parent, "economy")
    entry = next(stream, None)
    x = features(g)
    history = []
    rows = []
    while entry is not None:
        i, priority = entry
        rows.append(context(g, x, i, priority, history))
        label = int(y[i])
        history.append((i, label))
        try:
            entry = stream.send(label)
        except StopIteration:
            break
    rewards = np.array([v == 3 for _, v in history], float)
    first = (rewards.cumsum() == 1) * rewards
    tail = np.cumsum((rewards + first)[::-1])[::-1]
    return np.array(rows), np.column_stack([tail, rewards, first])


def fit(traces):
    x, y = map(np.vstack, zip(*traces, strict=True))
    precision = 4 * np.eye(x.shape[1]) + x.T @ x
    inv = np.linalg.inv(precision)
    coef = inv @ x.T @ y
    scale = float(np.sqrt(np.mean((x @ coef[:, 0] - y[:, 0]) ** 2)))
    return dict(coef=coef.tolist(), covariance=inv.tolist(), scale=scale)


def estimate(state, model):
    pred = state @ model["coef"]
    error = model["scale"] * np.sqrt(max(0, float(state @ model["covariance"] @ state)))
    return max(0, float(pred[0])), float(error), np.clip(pred[1:], 0, 1)


def model_arrays(model):
    return {k: np.asarray(v, float) for k, v in model.items()}


def gate(g, entry, history, estimate_row, rule, mode):
    """Compare stopping to continuing Economy, using a pessimistic estimated loss."""
    i, priority = entry
    if mode == "economy":
        return entry
    limit, margin, weight = rule
    if mode == "strict":
        limit *= 0.5
    if mode == "compact":
        limit *= 1.5
    if mode == "no_margin":
        margin = 0
    if mode == "no_priority":
        weight = 0
    value, error, _ = estimate_row
    upper = value + margin * error
    hits = sum(y == 3 for _, y in history)
    if len(history) >= 2:
        # Keep access for uncertain cases, long-record probes and known positives.
        protect = (
            hits
            or any(y == 4 for _, y in history)
            or g["ids"][-1] >= 20000
            or any(g["base"][j] in (0, 2) and y in (0, 2) and g["base"][j] != y for j, y in history)
        )
        if mode == "tail":
            protect = (
                g["ids"][-1] >= 20000
                or (not hits and protect)
                or (hits and history[-1][1] == 3)
                or not g["seed"][i]
            )
        if mode == "redundant" and not protect:
            # After concordant negatives, avoid another low-value check of the same kind.
            previous = {y for _, y in history}
            repeated = len(previous) == 1 and (
                g["base"][i] in previous or all(g["base"][j] == g["base"][i] for j, _ in history)
            )
            if repeated and upper < 1.5:
                return None
        if (mode == "no_guard" or not protect) and upper < limit:
            return None
    return i, priority + weight * min(1.0, upper)


def proposals(g, parent, cfg, mode="conservative"):
    if mode not in (*MODES, *EXPLORATORY):
        raise ValueError("Invalid conservative selector")
    stream = offers(g, parent, "economy")
    entry = next(stream, None)
    model = model_arrays(cfg["model"])
    x = features(g)
    history = []
    while entry is not None:
        estimate_row = estimate(context(g, x, *entry, history), model)
        choice = gate(g, entry, history, estimate_row, cfg["rule"], mode)
        if choice is None:
            return
        reply = yield choice
        history.append((entry[0], reply))
        try:
            entry = stream.send(reply)
        except StopIteration:
            break


def needs_second(confirm, base):
    if confirm == "protected":
        return base in (0, 2)
    if not isinstance(confirm, bool):
        raise ValueError("Invalid confirmation rule")
    return confirm


def verified_queue(streams, budget, confirm=False, graphs=None):
    """A second read consumes a slot. Disagreement or missing confirmation withholds F."""
    queue = schedule(streams, budget)
    pending = next(queue, None)
    used = 0
    while pending is not None and used < budget:
        k, i = pending
        y = yield k, i, 1
        used += 1
        if confirm == "protected" and graphs is None:
            raise ValueError("Missing original classes")
        base = graphs[k]["base"][i] if graphs is not None else None
        if y == 3 and needs_second(confirm, base):
            if used >= budget:
                return
            second = yield k, i, 2
            used += 1
            if second not in range(6):
                raise ValueError("Invalid second label")
            y = 3 if second == 3 else 4
        try:
            pending = queue.send(y)
        except StopIteration:
            break
