"""Patient-local facility location and hierarchical Bayesian acquisition."""

import numpy as np
from scipy.special import betaln, softmax, betainc
from src.graph_review import tier, score, transition, diffuse

MODES = ("diverse", "lean", "broad", "extended", "adaptive", "no_facility", "no_hierarchy", "no_graph")
EXPLORATORY = ("outreach", "capped")
CONTROLS = ("outreach_no_facility", "outreach_no_hierarchy", "outreach_no_probe")
ODDS = np.array([0.025, 0.25, 1, 4, 16])
CAP = 12


def shapes(rates):
    p = np.asarray(rates)[None, :]
    if p.shape != (1, 4) or not ((p > 0) & (p < 1)).all():
        raise ValueError("Invalid tier rates")
    means = ODDS[:, None] * p / (1 - p + ODDS[:, None] * p)
    return 6 * means, 6 * (1 - means)


def likelihood(a, b, success, fail):
    return (betaln(a + success, b + fail) - betaln(a, b)).sum(axis=-1)


def fit(samples):
    """Empirical Bayes. Each training patient supplies one integrated likelihood."""
    counts = []
    for graph, y in samples:
        strata = tier(graph)
        hits = np.bincount(strata[y == 3], minlength=4)
        total = np.bincount(strata[y != 4], minlength=4)
        counts.append([hits, total])
    hits, total = np.array(counts).transpose(1, 0, 2)
    rates = (0.25 + (hits / np.maximum(total, 1)).sum(0)) / (1 + (total > 0).sum(0))
    a, b = shapes(rates)
    ll = likelihood(a, b, hits[:, None, :], (total - hits)[:, None, :])
    weights = np.full(len(a), 1 / len(a))
    for _ in range(60):
        mass = softmax(ll + np.log(weights), axis=1).sum(0) + 0.5
        weights = mass / mass.sum()
    return dict(rates=rates.tolist(), weights=weights.tolist())


def predictive(params, success, fail, independent=False):
    a, b = shapes(params["rates"])
    weights = np.asarray(params["weights"])
    if weights.shape != ODDS.shape or not (weights > 0).all() or not np.isclose(weights.sum(), 1):
        raise ValueError("Invalid patient mixture")
    if independent:
        # Preserve the initial marginal means, then update each tier independently.
        p = weights @ (a / (a + b))
        return (6 * p + success) / (6 + success + fail)
    post = softmax(np.log(weights) + likelihood(a, b, success, fail))
    return post @ ((a + success) / (a + b + success + fail))


def facilities(graph):
    """Rows are candidate queries. Columns represent morphologies, classes and time bins."""
    n = len(graph["ids"])
    matrix = np.zeros((n, n + 11))
    rows = np.arange(n)
    matrix[rows[:, None], graph["edges"]] = graph["weights"]
    matrix[rows, rows] = 1
    matrix[rows, n + graph["base"]] = 1.25
    if n:
        bins = 4 * graph["ids"] // (int(graph["ids"][-1]) + 1)
        matrix[rows, n + 7 + bins] = 0.5
    matrix[:, :n] *= np.where(graph["seed"], 1.0, 0.25)
    return matrix


def gains(matrix, covered):
    return np.maximum(matrix - covered, 0).sum(1)


def outreach(graph, p, gain, history, linked, pos, neg, initial, rates, probe):
    """Exploratory alternative. Reserve a check for a different morphology after repeated N/V."""
    base = graph["base"]
    teacher, _, delta, _ = graph["scores"].T
    n = len(history)
    positives = sum(y == 3 for _, y in history)
    long_span = graph["ids"][-1] >= 10000
    if (n >= 8 and positives < 3) or (n >= 6 and not long_span):
        return None
    conflict = any(base[i] in (0, 2) and y in (0, 2) and base[i] != y for i, y in history[:3])
    prior_review = any(base[i] == 6 for i, _ in history)
    if n >= 2 and not (prior_review or positives or conflict):
        return None
    a = 4 * rates + 6 * pos
    b = 4 * (1 - rates) + 6 * neg + 0.25 * sum(y not in (3, 4) for _, y in history)
    eligible = graph["seed"] & ((base == 6) | (betainc(a, b, 0.02) <= 0.55))
    utility = (
        np.where(linked, np.maximum(0, initial), initial) + 0.4 * a / (a + b) + p + 3 * pos + 0.1 * gain
    ) / (1 + 3 * neg)
    if n >= 3:
        eligible = (n < 5) & conflict & (teacher >= 0.2) & (delta >= 0.2) & np.isin(base, [0, 2])
        utility[eligible] = (
            teacher[eligible] + 3 * pos[eligible] - neg[eligible] + 0.1 * gain[eligible] + p[eligible]
        )
    for i, y in history:
        if y not in (3, 4):
            utility[base == base[i]] *= 0.8
    if probe and n == 2 and history[0][1] == history[1][1] and history[0][1] in (0, 2):
        other = (base == 2 - history[0][1]) & (teacher >= 0.2)
        if other.any():
            eligible |= other
            utility[other] = 2 + teacher[other] * delta[other] + 0.3 * gain[other] + p[other]
    utility[~(eligible | linked)] = -np.inf
    return utility


def sequence(graph, cfg, mode="diverse"):
    """Update posterior and coverage only after a requested answer arrives."""
    if mode not in (*MODES, *EXPLORATORY, *CONTROLS):
        raise ValueError("Unknown selector")
    if not len(graph["ids"]):
        return
    strength, limit, floor, cap = cfg["rule"]
    if mode == "lean":
        limit, cap = 2, 5
    if mode == "broad":
        limit, floor = 4, 0.0
    # Extended is an unrestricted length control. Adaptive requires a long timeline.
    long_span = len(graph["ids"]) and graph["ids"][-1] >= 10000
    if mode in (*CONTROLS, "outreach", "extended") or (mode == "adaptive" and long_span):
        cap = CAP
    if mode == "no_facility":
        strength = 0
    if not 1 <= limit <= cap <= CAP:
        raise ValueError("Invalid budget")
    base = graph["base"]
    initial = score(graph, 0.25)
    strata = tier(graph)
    edges, weights = transition(graph)
    mat = facilities(graph)
    covered = np.zeros(mat.shape[1])
    normalizer = max(1, gains(mat, covered).max(initial=0))
    hits = np.zeros(4)
    failures = np.zeros(4)
    history = []
    teacher, _, delta, _ = graph["scores"].T
    while len(history) < cap:
        p = predictive(cfg["model"], hits, failures, mode in ("no_hierarchy", "outreach_no_hierarchy"))[
            strata
        ]
        pos, neg = diffuse(edges, weights, history, 1).T
        if mode == "no_graph":
            pos[:] = 0
            neg[:] = 0
        # A verified hit opens graph neighbours. Keep a separate route for contested seeds.
        linked = (pos > 0.025) & (pos > neg)
        gain = gains(mat, covered) / normalizer
        if mode == "outreach_no_facility":
            gain.fill(0)
        if mode in (*EXPLORATORY, *CONTROLS):
            utility = outreach(
                graph,
                p,
                gain,
                history,
                linked,
                pos,
                neg,
                initial,
                np.array(cfg["model"]["rates"])[strata],
                mode != "outreach_no_probe",
            )
            if utility is None:
                return
            for i, _ in history:
                utility[i] = -np.inf
        else:
            eligible = graph["seed"].copy()
            if len(history) >= limit:
                conflict = any(
                    base[i] in (0, 2) and y in (0, 2) and y != base[i] for i, y in history[:3]
                )
                eligible &= (len(history) < 5) & (
                    (base == 6) | ((teacher >= 0.2) & (delta >= 0.2) & conflict & (len(history) >= 3))
                )
            if len(history) == 2 and limit == 3:
                eligible &= (base == 6) | (teacher >= 0.2) | (delta >= 0.2)
            if len(history) >= 2:
                eligible &= (p >= floor) | (base == 6)
            if mode == "adaptive" and len(history) >= 6 and hits.sum() < 2:
                return
            if len(history) >= 8 and hits.sum() < 3:
                return
            utility = np.where(linked, np.maximum(0, initial), initial)
            utility = (utility + 1.5 * p + 3 * pos + strength * gain) / (1 + 3 * neg)
            utility[~(eligible | linked)] = -np.inf
            for i, y in history:
                if y not in (3, 4):
                    utility[base == base[i]] *= 0.8
                utility[i] = -np.inf
        if not np.isfinite(utility).any():
            return
        j = int(np.argmax(utility))
        answer = yield j
        if answer not in range(6):
            raise ValueError("Invalid answer")
        history.append((j, answer))
        covered = np.maximum(covered, mat[j])
        if answer != 4:
            (hits if answer == 3 else failures)[strata[j]] += 1
