"""Online reviewer allocation under uncertainty about which reader will drift."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import exp, log
from random import Random

from src.bandit_review import schedule
from src.reviewer_consensus import Case, choose, stratum
from src.reviewer_drift import lower_probability

MODES = ("robust", "no_dro", "no_limits", "fixed_weights")
EXPLORATORY = ("pooled", "corroborated")
POOLED = (*EXPLORATORY, "symmetric")
PARAMS = dict(
    radius=0.18,
    probe=0.16,
    prior=0.10,
    decay=0.96,
    sensitivity_loss=0.2,
    false_increase=0.125,
    v_cost=2.0,
    minimum_negatives=2,
)


def stressed(rates):
    se, fp = rates
    return se * (1 - PARAMS["sensitivity_loss"]), fp + (1 - fp) * PARAMS["false_increase"]


@dataclass
class Evidence:
    log_ratio: float = 0.0
    seen: set = field(default_factory=set)

    def probability(self):
        prior = PARAMS["prior"]
        return 1 / (1 + (1 / prior - 1) * exp(-self.log_ratio))

    def observe(self, key, p, rates, answer, history):
        # Limit within-record dependence. One observation per reader and prior band.
        low = p <= 0.2
        if answer == 4 or (key, low) in self.seen or (not low and p < 0.6):
            return
        if low and not any(y not in (3, 4) for _, y in history):
            return
        self.seen.add((key, low))
        se, fp = rates
        bad_se, bad_fp = stressed(rates)
        expected = p * se + (1 - p) * fp
        adverse = p * bad_se + (1 - p) * bad_fp
        ratio = adverse / expected if answer == 3 else (1 - adverse) / (1 - expected)
        self.log_ratio = max(-1.5, min(5, PARAMS["decay"] * self.log_ratio + log(ratio)))


def minimax(costs, increments, radius):
    """Minimize sum(cost*x) + radius*max(increment*x) on the probability simplex.

    For a fixed maximum exposure z, greedily fill the lowest costs up to
    z/increment. The resulting objective is piecewise linear in z. Its
    minimum occurs at a prefix breakpoint, including full concentration.
    """
    if not costs or costs.keys() != increments.keys() or not 0 <= radius <= 1:
        raise ValueError("Invalid ambiguity set")
    order = sorted(costs, key=lambda k: (costs[k], k))
    total = weighted = 0.0
    best = float("inf")
    count = 0
    for i, k in enumerate(order):
        if not increments[k] > 0:
            raise ValueError("Nonpositive stress increment")
        total += 1 / increments[k]
        weighted += costs[k] / increments[k]
        loss = (weighted + radius) / total
        if loss <= best + 1e-14:
            count = i + 1
            best = loss
    support = order[:count]
    scale = sum(1 / increments[k] for k in support)
    return {k: (1 / increments[k] / scale if k in support else 0.0) for k in order}


def weights(pool, belief, p, base, mode):
    if mode == "fixed_weights":
        return dict.fromkeys(pool, 1 / len(pool))
    radius = 0 if mode == "no_dro" else PARAMS["radius"]
    if mode in POOLED:
        # Share historical rates within a stratum for allocation only. Scoring
        # each actual vote still uses the individual audit and prior evidence.
        center = tuple(sum(col) / len(pool) for col in zip(*pool.values(), strict=True))
        pool = dict.fromkeys(pool, center)
        radius = 0.04
    penalty = PARAMS["v_cost"] if base == 2 else 1
    costs, delta = {}, {}
    for r, (se, fp) in pool.items():
        alt_se, alt_fp = stressed((se, fp))
        delta[r] = p * (se - alt_se) + penalty * (1 - p) * (alt_fp - fp)
        costs[r] = p * (1 - se) + penalty * (1 - p) * fp + (1 - radius) * belief[r] * delta[r]
    robust = minimax(costs, delta, radius)
    probe = PARAMS["probe"]
    return {k: x * (1 - probe) + probe / len(pool) for k, x in robust.items()}


def adjusted(rates, q):
    # Only excess suspicion above the prior discounts vote reliability.
    fraction = max(0, (q - PARAMS["prior"]) / (1 - PARAMS["prior"]))
    return tuple(a + fraction * (b - a) for a, b in zip(rates, stressed(rates), strict=True))


@dataclass
class WeightedCase(Case):
    share: float = 0.0
    suspicion: float = 0.0
    needs_confirmation: bool = False


def review_order(cases, graphs, readers, belief, limits, mode):
    """Apply class-specific constraints before allocating remaining slots."""
    negative = Counter(c.key for c in cases if c.first not in (3, 4))
    positive = Counter(c.key for c in cases if c.first == 3)
    if mode in ("corroborated", "symmetric"):
        matches = {
            (c.key, c.first)
            for c in cases
            if c.first in (0, 2) and graphs[c.key]["base"][c.node] == c.first
        }
    for j, c in enumerate(cases):
        if c.first == 4:
            continue
        base = int(graphs[c.key]["base"][c.node])
        if c.first != 3 and base == 2:
            continue
        p = c.score
        if c.first == 3:
            if negative[c.key] < PARAMS["minimum_negatives"]:
                continue
            cutoff = limits.get(str(base), 0.0)
            if mode in ("corroborated", "symmetric") and (c.key, base) not in matches:
                # Keep the previous V floor when there is no other
                # beat agreeing with the original class.
                cutoff = 0.5 if base == 2 else 0.0
            if positive[c.key] == 1 and p < cutoff:
                c.needs_confirmation = True
                c.accepted = False
            if not c.needs_confirmation and p >= (0.70 if base == 2 else 0.60):
                continue
        pool = readers[stratum(base)]
        eligible = {r: adjusted(v, belief[r]) for r, v in pool.items() if r != c.reader}
        other = choose(eligible, p)
        rates = eligible[other]
        se, fp = rates
        if c.first == 3:
            gain = (1 - p) * (1 - fp) - p * (1 - se)
            gain *= PARAMS["v_cost"] if base == 2 else 1
            if c.needs_confirmation:
                # The default action is now to retain the original class.
                gain = p * se - (1 - p) * fp
        else:
            if lower_probability(p, rates, True, True, False) < 0.75:
                continue
            gain = p * se - (1 - p) * fp
        if gain > 0:
            yield -gain, j, c, other, rates


def weighted_queue(streams, graphs, predict, budget, readers, cases, limits, mode="robust", tie_seed=0):
    if not streams or cases or mode not in (*MODES, *POOLED):
        raise ValueError("Invalid reviewer queue")
    draws = Random(tie_seed) if mode == "symmetric" else None
    if mode == "no_limits":
        limits = {}
    evidence = {r: Evidence() for r in readers["nv"]}
    deficits = defaultdict(Counter)
    histories = {k: () for k in streams}
    queue = schedule(streams, budget)
    step = next(queue, None)
    while step is not None:
        key, i = step
        base = int(graphs[key]["base"][i])
        pool = readers[stratum(base)]
        h = histories[key]
        p = predict(key, h, i)
        belief = {r: m.probability() for r, m in evidence.items()}
        mix = weights(pool, belief, p, base, mode)
        # The pooled ablations carry credit across class boundaries.
        credit = deficits[None if mode in POOLED else base]
        credit.update(mix)
        r = min(mix, key=lambda k: (-credit[k], k))
        if draws is not None:
            tied = sorted(k for k in mix if credit[r] - credit[k] < 1e-12)
            if len(tied) > 1:
                r = draws.choice(tied)
        credit[r] -= 1
        c = WeightedCase(key, i, p, r, share=mix[r], suspicion=belief[r])
        cases.append(c)
        y = yield c, r, 1
        if y not in range(6):
            raise ValueError("Invalid first vote")
        c.first = y
        c.accepted = y == 3
        if y != 4:
            c.score = lower_probability(p, adjusted(pool[r], belief[r]), y == 3)
        evidence[r].observe(key, p, pool[r], y, h)
        histories[key] += ((i, y),)
        try:
            step = queue.send(y)
        except StopIteration:
            break

    belief = {r: m.probability() for r, m in evidence.items()}
    audits = sorted(review_order(cases, graphs, readers, belief, limits, mode))
    for _, _, c, other, rates in audits[: budget - len(cases)]:
        c.other = other
        c.accepted = False
        y = yield c, other, 2
        if y not in range(6):
            raise ValueError("Invalid second vote")
        c.second = y
        if y == 4:
            continue
        base = int(graphs[c.key]["base"][c.node])
        c.score = lower_probability(c.score, rates, y == 3, True, c.first == 3)
        if c.first == y == 3:
            c.accepted = c.score >= 0.5
        elif base != 2 and not c.needs_confirmation and 3 in (c.first, y):
            c.accepted = c.score >= 0.75
