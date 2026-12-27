"""Patient-local morphology graph and Bayesian acquisition for verified F review."""

import numpy as np
from scipy.special import betainc

MODES = ("graph", "compact", "broad", "no_graph", "no_adaptation", "one_hop", "no_stop")
K = 6
CAP = 8
EXPLORATORY = ("balanced", "coverage")


def adapt(wave):
    """Shrink the patient covariance before whitening. Retain the original QRS scale."""
    w = wave.astype(float)
    centered = w - np.median(w, axis=0)
    cov = centered.T @ centered / len(w)
    values, vectors = np.linalg.eigh(cov)
    ridge = max(0.002, float(np.trace(cov)) / 32)
    weights = np.sqrt(ridge / (np.maximum(0, values) + ridge))
    # Retain a raw component to avoid losing the dominant morphology axis.
    return np.column_stack([w * 0.8, (centered @ vectors) * weights * 0.6])


def affinity(x):
    dot = x @ x.T
    size = np.diag(dot)
    d = np.maximum(0, size[:, None] + size[None, :] - 2 * dot)
    np.fill_diagonal(d, np.inf)
    ids = np.argsort(d, axis=1, kind="stable")[:, : min(K, max(0, len(x) - 1))]
    a = np.exp(-np.take_along_axis(d, ids, axis=1) / 0.006)
    return ids.astype(np.int32), a.astype(np.float32)


def build(base, wave, seeds):
    """Expand high-ranking seeds with neighbours in the raw and patient-adapted spaces."""
    ids = np.asarray(seeds["ids"], int)
    if (
        base.ndim != 1
        or wave.shape != (len(base), 32)
        or not np.isfinite(wave).all()
        or not len(base)
        or not np.isin(base, [0, 1, 2, 3, 4, 6]).all()
    ):
        raise ValueError("Invalid timeline")
    if (
        (ids < 0).any()
        or (ids >= len(base)).any()
        or (np.diff(ids) <= 0).any()
        or not np.array_equal(base[ids], seeds["base"])
        or not np.isin(base[ids], [0, 2, 4, 6]).all()
    ):
        raise ValueError("Invalid seeds")
    raw = wave.astype(float)
    local = adapt(raw)
    eligible = np.flatnonzero(np.isin(base, [0, 2, 4, 6]))
    selected = [ids]
    for x in (raw, local):
        pool = x[eligible]
        norm = (pool * pool).sum(1)
        for i in ids:
            dist = norm - 2 * (pool @ x[i])
            selected.append(eligible[np.argsort(dist, kind="stable")[:9]])
    nodes = np.unique(np.concatenate(selected))
    a, b = affinity(local[nodes])
    c, d = affinity(raw[nodes])
    positions = np.searchsorted(nodes, ids)
    features = np.zeros((len(nodes), 4), np.float32)
    features[positions] = np.column_stack(
        [seeds[k] for k in ("teacher", "evidence", "disagreement", "shift")]
    )
    if not ((features >= 0) & (features <= 1.00001)).all():
        raise ValueError("Invalid ranking features")
    return dict(
        ids=nodes,
        base=base[nodes],
        seed=np.isin(nodes, ids),
        scores=features,
        edges=a,
        weights=b,
        raw_edges=c,
        raw_weights=d,
    )


def transition(graph, raw=False):
    key = "raw_" if raw else ""
    e, w = graph[key + "edges"], graph[key + "weights"]
    n = len(graph["ids"])
    if (
        e.shape != w.shape
        or len(e) != n
        or (e < 0).any()
        or (e >= n).any()
        or not ((w >= 0) & (w <= 1)).all()
    ):
        raise ValueError("Invalid graph edges")
    return e, w / np.maximum(1.0, w.sum(1, keepdims=True))


def diffuse(edges, weights, history, hops=5):
    """Clamped positive and negative evidence. Weakly connected components lose mass."""
    state = np.zeros((len(edges), 2))
    labels = [(i, int(y != 3)) for i, y in history if y != 4]
    if not labels:
        return state
    for i, c in labels:
        state[i, c] = 1.0
    for _ in range(hops):
        state = 0.92 * (weights[:, :, None] * state[edges]).sum(1)
        for i, c in labels:
            state[i] = 0
            state[i, c] = 1
    return state


def score(graph, bonus):
    t, p, delta, shift = graph["scores"].T.astype(float)
    strength = (0.65 * t + 0.35 * p) * (1 + 0.2 * shift + 0.15 * delta)
    # First proposals cover more than one parent class.
    strength[~graph["seed"]] = -np.inf
    for label in (0, 2):
        subset = np.flatnonzero((graph["base"] == label) & (t >= 0.20))
        if len(subset):
            strength[subset[np.argmax(t[subset])]] += bonus
    deferred = np.flatnonzero((graph["base"] == 6) & graph["seed"])[:3]
    strength[deferred] += np.linspace(1.7, 1.4, len(deferred))
    return strength


def tier(graph):
    """Order within the patient's teacher ranking, independent of reference labels."""
    t = graph["scores"][:, 0]
    ids = np.flatnonzero(graph["seed"])
    order = ids[np.argsort(-t[ids], kind="stable")]
    bins = np.full(len(t), 3, int)
    bins[order] = 2
    bins[order[:5]] = 1
    bins[order[:2]] = 0
    return bins


def sequence(graph, cfg, mode="graph"):
    """Request a single node at a time. No label is inferred as a decision."""
    if mode not in (*MODES, *EXPLORATORY):
        raise ValueError("Invalid graph mode")
    bonus, limit, risk = cfg["rule"]
    if mode == "compact":
        limit = min(2, limit)
    elif mode == "broad":
        limit = 5
        risk = max(0.65, risk)
    initial = score(graph, bonus)
    edges, weights = transition(graph, mode == "no_adaptation")
    rates = np.array(cfg["rates"])[tier(graph)]
    history = []
    while len(history) < (6 if mode == "balanced" else CAP):
        if mode == "coverage" and sum(y == 3 for _, y in history) >= 5:
            return
        evidence = diffuse(edges, weights, history, 1 if mode == "one_hop" else 5)
        if mode == "no_graph":
            evidence[:] = 0
        pos, neg = evidence.T
        # Fractional pseudo-counts transfer evidence to graph neighbours.
        a = 4 * rates + 6 * pos
        b = 4 * (1 - rates) + 6 * neg + 0.25 * sum(y not in (3, 4) for _, y in history)
        posterior = a / (a + b)
        # Risk that the local F yield is below the minimum useful rate.
        failure = betainc(a, b, 0.02)
        utility = initial.copy()
        promoted = (pos > 0.025) & (pos > neg)
        utility[promoted] = np.maximum(utility[promoted], 0)
        utility = (utility + 0.4 * posterior + 3 * pos) / (1 + 3 * neg)
        threshold = risk
        if mode in EXPLORATORY and len(history) >= limit:
            # Reserve at most two late checks for unresolved teacher/student disagreements.
            threshold = 0.65
            conflict = any(
                graph["base"][i] in (0, 2) and y in (0, 2) and graph["base"][i] != y
                for i, y in history[:3]
            )
            if len(history) < 5 and conflict:
                t, _, delta, _ = graph["scores"].T
                contested = (delta >= 0.20) & (t >= 0.20) & np.isin(graph["base"], [0, 2])
                promoted |= contested
                utility[contested] = t[contested] + 3 * pos[contested] - neg[contested]
        if mode != "no_stop":
            blocked = failure > threshold
            if mode == "coverage":
                # Preserve earlier referrals even when the predicted yield is low.
                blocked &= graph["base"] != 6
            utility[blocked] = -np.inf
        if len(history) >= limit:
            utility[~promoted] = -np.inf
        for i, y in history:
            if y not in (3, 4):
                # Damp repetitive high-scoring parent classes after a negative answer.
                utility[graph["base"] == graph["base"][i]] *= 0.8
            utility[i] = -np.inf
        if not np.isfinite(utility).any():
            return
        i = int(np.argmax(utility))
        answer = yield i
        if answer not in range(6):
            raise ValueError("Invalid answer")
        history.append((i, answer))


def review(graph, cfg, mode, peaks, verified):
    return verify_requests(sequence(graph, cfg, mode), graph["ids"], peaks, verified)


def verify_requests(stream, ids, peaks, verified):
    """Accept only explicit F replies matching this patient’s next requested peak."""
    if len(np.unique(peaks)) != len(peaks):
        raise ValueError("Ambiguous peaks")
    pending = next(stream, None)
    accepted = set()
    for peak, label in verified:
        if pending is None or peak != peaks[ids[pending]] or label not in set("NSVFQX"):
            raise ValueError("Expected the next requested peak and an NSVFQX label")
        if label == "F":
            accepted.add(int(ids[pending]))
        try:
            pending = stream.send("NSVFQX".index(label))
        except StopIteration:
            pending = None
    return accepted, None if pending is None else int(ids[pending])
