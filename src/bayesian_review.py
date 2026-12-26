"""Patient-local Bayesian label selection for the offline two-lead review tool."""

import numpy as np
from scipy.special import digamma, xlogy
from src.active_review import Review, INTERMEDIATE, features, consensus, choose, waveform, ENCODERS
from src.shot_policy import annotations

LATE_RULE = (*INTERMEDIATE[:3], 0.10)


def information(a, b):
    """Expected reduction in entropy from one Beta-Bernoulli observation, in nats."""
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(a > 0) and np.all(b > 0)):
        raise ValueError("Invalid Beta parameters")
    n = a + b
    p = a / n
    q = b / n
    return np.maximum(
        0, -xlogy(p, p) - xlogy(q, q) + p * digamma(a + 1) + q * digamma(b + 1) - digamma(n + 1)
    )


def posterior(pool, ids, morphology=True):
    # Local fractional likelihood. Similar beats borrow evidence from the reviewed set.
    prior = pool.base[ids].clip(0.001, 0.999)
    a = 1.5 * prior
    b = 1.5 * (1 - prior)
    novelty = np.ones(len(ids))
    if pool.history:
        seen = np.asarray(pool.history)
        if morphology:
            waves = np.einsum("ild,jld->ijl", pool.w[ids], pool.w[seen]).min(2)
            learned = pool.z[ids] @ pool.z[seen].T
            affinity = (0.6 * waves + 0.4 * learned).clip(-1, 1)
            weights = np.exp(12 * (affinity - 1))
            novelty = 1 - weights.max(1)
        else:
            weights = np.broadcast_to(0.1, (len(ids), len(seen)))
        f = pool.labels[seen] == 3
        a += weights[:, f].sum(1)
        b += weights[:, ~f].sum(1)
    return a, b, novelty


def candidate(pool, start, end, mode):
    ids = np.flatnonzero(pool.valid[start:end] & (pool.labels[start:end] < 0)) + start
    if not len(ids):
        return None, 0.0
    a, b, novelty = posterior(pool, ids, mode != "no_shape")
    if mode == "no_bayes":
        gain = pool.base[ids] * (1 - pool.base[ids])
        mean = pool.base[ids]
    else:
        gain = information(a, b)
        mean = a / (a + b)
    score = (gain + 0.18 * mean) * (0.65 + 0.35 * novelty)
    if not (pool.labels == 0).any():
        # Obtain a negative reference if all early reviews missed N.
        score = np.where(pool.prior[ids] == 0, 0.5 * (1 - mean), score)
    j = score.argmax()
    return int(ids[j]), float(score[j])


def horizon(n, step):
    return n * (10 + 3 * step) // 50


def make_pool(x, z, p, valid, scores, cut):
    return Review(x[:cut], {k: v[:cut] for k, v in z.items()}, p[:cut], valid[:cut], scores[:cut])


def schedule(x, z, p, valid, scores, ask, *, mode="adaptive", cost=0.16, limit=15):
    """Ask up to five seed questions, then spend remaining labels on useful new windows.

    A callback returning None suspends the replay before that label is observed.
    """
    if (
        mode not in ("adaptive", "prefix", "fixed", "no_shape", "no_bayes")
        or not isinstance(limit, (int, np.integer))
        or not 5 <= limit <= 15
        or not 0 <= cost <= 1
    ):
        raise ValueError("Invalid review settings")
    n = len(p)
    if scores.shape != (n, 2) or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Invalid ranker alignment")
    start = horizon(n, 0)
    pool = make_pool(x, z, p, valid, scores, start)
    requests = []

    def request(i, step, utility):
        answer = ask(i)
        if answer is None:
            return False
        pool.observe(i, answer)
        requests.append([i, int(answer), step, round(utility, 7)])
        return True

    for _ in range(5):
        i = pool.next()
        if i is None:
            break
        if not request(i, 0, 0.0):
            return requests, "pending", i
    moving = mode not in ("prefix", "fixed")

    def done():
        if mode != "fixed" and (pool.labels == 0).any() and (pool.labels == 3).any():
            return "supported"
        if len(requests) >= limit:
            return "limit"
        return None

    if reason := done():
        return requests, reason, None
    if moving:
        pool = make_pool(x, z, p, valid, scores, horizon(n, 10))
        for i, label, _, _ in requests:
            pool.observe(i, label)
    for step in range(1, 11):
        lo, hi = (horizon(n, step - 1), horizon(n, step)) if moving else (0, start)
        i, utility = candidate(pool, lo, hi, mode)
        if i is None or (mode != "fixed" and utility < cost):
            if moving:
                continue
            break
        if not request(i, step if moving else 0, utility):
            return requests, "pending", i
        if reason := done():
            return requests, reason, None
    return requests, "exhausted", None


def decide(x, z, p, valid, scores, requests, *, corroborate=False):
    """Only alter predictions after the final review window and a three-beat gap."""
    cut = horizon(len(p), max((r[2] for r in requests), default=0))
    begin = min(cut + 3, len(p))
    pool = make_pool(x, z, p, valid, scores, cut)
    for i, label, _, _ in requests:
        pool.observe(i, label)
    args = pool, x, z, p, valid, begin
    joint = consensus(features(*args, exemplar=True), features(*args, exemplar=True, semi=False))
    rule = LATE_RULE if cut > len(p) // 5 else INTERMEDIATE
    if corroborate and cut > len(p) // 5:
        # Exploratory alternative for late support. Both rankers must agree on each change.
        rule = (0.9, *INTERMEDIATE[1:])
        reject = scores[joint["index"]].min(axis=1) < 0.5
        joint["similarity"][reject] = -1
    return choose(joint, rule), begin


def ventricular_matches(x, z, p, valid, scores, path, begin, *, strict=False):
    """Challenge original F calls only with a reviewed V exemplar and a verified N contrast."""
    anchors = np.array([i for i, y, _, _ in path if y == 2], int)
    other = np.array([i for i, y, _, _ in path if y in (0, 3)], int)
    if not len(anchors) or not any(y == 0 for _, y, _, _ in path):
        return np.empty(0, int)
    if any(i < 0 or i + 3 >= begin or not valid[i] for i in np.r_[anchors, other]):
        raise ValueError("Invalid reviewed exemplar")
    threshold = 0.05 if strict else 0.5
    idx = np.flatnonzero((np.arange(len(p)) >= begin) & valid & (p == 3) & (scores.max(1) <= threshold))
    if not len(idx):
        return idx
    wave = waveform(x[idx])

    def similarity(ids):
        return np.einsum("qld,nld->qnl", wave, waveform(x[ids])).min(2)

    matches = similarity(anchors)
    best = anchors[matches.argmax(1)]
    shape = matches.max(1)
    use = (shape >= (0.98 if strict else 0.9)) & (shape - similarity(other).max(1) >= 0.05)
    confidence = shape.copy()
    for k in ENCODERS:
        v = z[k]
        sim = (v[idx] * v[best]).sum(1)
        use &= (sim >= (0.9 if strict else 0.6)) & (sim - (v[idx] @ v[other].T).max(1) >= 0.10)
        confidence += sim
    keep = np.flatnonzero(use)
    return idx[keep[np.argsort(-confidence[keep], kind="stable")[:10]]]


def replay(x, z, p, valid, scores, peaks, reviewed, *, corroborate=False, **settings):
    labels = annotations(peaks, reviewed, valid)
    answers = iter(reviewed)

    def ask(i):
        answer = next(answers, None)
        if answer is None:
            return None
        if peaks[i] != answer[0]:
            raise ValueError("Unexpected peak in sequential review")
        return labels[i]

    path, reason, pending = schedule(x, z, p, valid, scores, ask, **settings)
    if len(path) != len(reviewed):
        raise ValueError("Answers after stopping")
    if pending is not None:
        return pending, {}, None
    changed, begin = decide(x, z, p, valid, scores, path, corroborate=corroborate)
    decisions = dict.fromkeys(changed, "F")
    if corroborate:
        corrected = ventricular_matches(x, z, p, valid, scores, path, begin)
        decisions.update(dict.fromkeys(corrected, "V"))
    return None, decisions, begin
