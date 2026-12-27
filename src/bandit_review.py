"""Patient-local contextual UCB over the pending proposals of three review policies."""

import numpy as np
from src.diverse_review import sequence as diverse
from src.graph_review import sequence as graph_policy, tier, transition

CAP = 12
MODES = ("bandit", "frugal", "wide", "greedy", "fixed", "no_update", "no_fairness", "unweighted")


EXPLORATORY = ("reserve", "economy", "no_probe", "no_reservation")


def features(g):
    """Fixed node features. No patient ID, database identifier or answer is a predictor."""
    _, w = transition(g)
    t, p, d, z = g["scores"].T.astype(float)
    classes = (g["base"][:, None] == [0, 2, 4, 6]).astype(float)
    rank = (tier(g)[:, None] == np.arange(4)).astype(float)
    return np.column_stack((classes, rank, t, p, d, z, t * d, t * z, w.sum(1), classes * t[:, None]))


def prior(records, balanced=True):
    """Ridge initialization with equal total weight per nonempty development patient."""
    moments = []
    for g, y in records:
        keep = y != 4
        if keep.any():
            x = features(g)[keep]
            r = (y[keep] == 3).astype(float)
            moments.append((x.T @ x, x.T @ r, len(x)))
    size = sum(m[2] for m in moments)
    a = np.eye(len(moments[0][1]))
    b = np.zeros(len(a))
    for gram, target, n in moments:
        weight = 1 / n if balanced else len(moments) / size
        a += gram * weight
        b += target * weight
    return np.linalg.solve(a, b).tolist()


def update(inv, theta, x, reward):
    """Rank-one recursive least squares update from a single verified action."""
    v = inv @ x
    denom = 1 + x @ v
    return inv - np.outer(v, v) / denom, theta + v * (reward - x @ theta) / denom


def reserve(g, history):
    """Probe consensus when two ordinary negative replies already covered both parent classes."""
    if (
        len(history) != 2
        or set(history.values()) != {0, 2}
        or any(g["base"][i] != y for i, y in history.items())
    ):
        return None
    t, p, d, _ = g["scores"].T
    eligible = g["seed"] & np.isin(g["base"], [0, 2]) & (t >= 0.2)
    eligible[list(history)] = False
    pool = np.flatnonzero(eligible)
    if not len(pool):
        return None
    support = p[pool] - 0.5 * d[pool]
    return int(pool[np.argmax(support)])


def offers(g, cfg, mode="bandit"):
    """Yield (local node, scheduling priority). Only advance experts on observed answers."""
    if mode not in (*MODES, *EXPLORATORY):
        raise ValueError("Invalid bandit mode")
    if not len(g["ids"]):
        return
    alpha, penalty, depth = cfg["rule"]
    if mode == "frugal":
        depth = 2
    if mode == "wide":
        depth = 5
    x = features(g)
    theta = np.array(cfg["pooled" if mode == "unweighted" else "theta"], float)
    inv = np.eye(x.shape[1]) / 3
    if theta.shape != (len(inv),) or not np.isfinite(theta).all():
        raise ValueError("Invalid prior")
    experts = [
        graph_policy(g, cfg["graph"], "coverage"),
        diverse(g, cfg["diverse"], "diverse"),
        diverse(g, cfg["diverse"], "outreach"),
    ]
    current = [next(e, None) for e in experts]
    history = {}
    long = g["ids"][-1] >= 20000
    t, _, d, _ = g["scores"].T
    for n in range(CAP if long else 8):
        for j, stream in enumerate(experts):
            while current[j] in history:
                try:
                    current[j] = stream.send(history[current[j]])
                except StopIteration:
                    current[j] = None
        hits = sum(y == 3 for y in history.values())
        deferred = any(g["base"][i] == 6 for i in history)
        conflict = any(
            g["base"][i] in (0, 2) and y in (0, 2) and g["base"][i] != y for i, y in history.items()
        )
        if not hits and n >= 2:
            if n >= depth and not conflict:
                return
            if n >= 5:
                return
        if n >= 6 and hits < 2:
            return
        if n >= 8 and hits < 3:
            return
        ids = np.array(sorted({i for i in current if i is not None}), int)
        if not len(ids):
            return
        # The long-record expert can exploit supported neighbours up to twelve times.
        votes = np.array([[i == c for c in current] for i in ids], float)
        bias = votes @ ([0.1, 0.08, 1.0] if long else [0.35, 0.22, 0.18])
        context = x[ids]
        value = context @ theta
        width = np.sqrt(np.maximum(0, (context @ inv * context).sum(1)))
        explore = alpha * (1 + 0.3 * n if hits == 0 else 0.3 / (1 + hits))
        if mode == "greedy":
            explore = 0
        if mode == "fixed":
            explore = alpha
        utility = bias + value + explore * width
        j = int(np.argmax(utility))
        alternative = None
        if mode in EXPLORATORY:
            unknown = any(y == 4 for y in history.values())
            repeated = len(set(history.values())) == 1
            if not hits and n >= 3 and (long or not (conflict or unknown)):
                return
            if not hits and n == 2 and not (deferred or conflict or unknown):
                alternative = reserve(g, history)
                if alternative is not None and g["scores"][alternative, 1] - 0.5 * d[alternative] < (
                    0.75 if mode == "economy" else 0.55
                ):
                    return
                if alternative is None and (
                    not repeated
                    or not any(
                        g["base"][i] in (0, 2) and g["base"][i] != next(iter(history.values()))
                        for i in ids
                    )
                ):
                    return
                if mode == "no_probe":
                    alternative = None
            if n == 2 and not hits and not long and not unknown:
                # Favor the pending Coverage check after two negatives.
                if current[0] is not None:
                    j = int(np.flatnonzero(ids == current[0])[0])
            if not hits and n >= 3 and conflict and current[0] is not None:
                j = int(np.flatnonzero(ids == current[0])[0])
        elif n >= 2 and not hits and not deferred and not conflict and (t[ids] + d[ids]).max() < penalty:
            return
        i = int(ids[j]) if alternative is None else alternative
        confidence = value[j] + explore * width[j]
        if alternative is not None:
            confidence = x[i] @ theta + explore * np.sqrt(max(0, x[i] @ inv @ x[i]))
        priority = float(confidence + 0.5 * hits / (1 + n) + 0.1 * t[i])
        if mode in EXPLORATORY:
            if mode != "no_reservation":
                if n == 2:
                    priority += 2
                elif not hits and (conflict or (unknown and n == 3)):
                    priority += 1
            if hits:
                priority += 0.35 * hits / n
            priority += 0.08 * (hits == 0) - 0.02 * n
        elif mode != "no_fairness":
            priority += 0.18 * (hits == 0) - 0.055 * n
        answer = yield i, priority
        if answer not in range(6):
            raise ValueError("Invalid answer")
        history[i] = answer
        if answer != 4 and mode != "no_update":
            inv, theta = update(inv, theta, x[i], float(answer == 3))


def sequence(g, cfg, mode="bandit"):
    stream = offers(g, cfg, mode)
    entry = next(stream, None)
    while entry is not None:
        reply = yield entry[0]
        try:
            entry = stream.send(reply)
        except StopIteration:
            return


def schedule(streams, budget, fair=True):
    """Run a finite queue without precomputing future patient outcomes."""
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("Invalid shared budget")
    if not budget:
        return
    choices = {k: next(s, None) for k, s in streams.items()}
    cost = dict.fromkeys(choices, 0)
    for step in range(budget):
        active = [k for k in choices if choices[k] is not None]
        if not active:
            return

        # Give each active patient a first and second opportunity before further allocation.
        def order(k):
            return (min(2, cost[k]) if fair else 0, -choices[k][1], k)

        key = min(active, key=order)
        reply = yield key, choices[key][0]
        if reply not in range(6):
            raise ValueError("Invalid answer")
        cost[key] += 1
        if step + 1 == budget:
            return
        try:
            choices[key] = streams[key].send(reply)
        except StopIteration:
            choices[key] = None
