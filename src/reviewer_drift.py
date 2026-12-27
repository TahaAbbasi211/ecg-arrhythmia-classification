"""Online reviewer monitoring and guarded F decisions for offline research."""

from collections import Counter
from dataclasses import dataclass, field
from math import log

from src.bandit_review import schedule
from src.reviewer_consensus import Case, choose, posterior, stratum

MODES = ("guarded", "static", "audit", "lock_v")
EXPLORATORY = ("balanced", "supported")
ROTATING = (*EXPLORATORY, "matched", "screened")
RULE = dict(
    alarm=log(8),
    minimum=6,
    excess=0.15,
    miss=0.35,
    contamination=0.05,
    copy=0.50,
    negatives=2,
    split=0.75,
)


@dataclass
class Monitor:
    """Two one-sided likelihood CUSUMs on observable primary replies."""

    excess: float = 0.0
    deficit: float = 0.0
    count: int = 0
    alarm_at: int | None = None

    def observe(self, p, rates, label, step):
        if self.alarm_at is not None or label == 4:
            return
        se, fp = rates
        nominal = p * se + (1 - p) * fp
        more = nominal + (1 - p) * (1 - fp) * RULE["excess"]
        fewer = nominal - p * se * RULE["miss"]

        def update(old, alt):
            ratio = alt / nominal if label == 3 else (1 - alt) / (1 - nominal)
            return max(0.0, old + log(ratio))

        self.excess = update(self.excess, more)
        self.deficit = update(self.deficit, fewer)
        self.count += 1
        if self.count >= RULE["minimum"] and max(self.excess, self.deficit) >= RULE["alarm"]:
            self.alarm_at = step


@dataclass
class DiverseMonitor(Monitor):
    """Use one low-prior and one high-prior observation per record and reader."""

    seen: set = field(default_factory=set)

    def observe_case(self, case, rates, step):
        p = case.prior
        low = p <= 0.2
        key = (case.key, low)
        if self.alarm_at or case.first == 4 or key in self.seen or (not low and p < 0.6):
            return
        self.seen.add(key)
        self.count += 1
        se, fp = rates
        nominal = p * se + (1 - p) * fp
        if low:
            alt = nominal + (1 - p) * (1 - fp) * RULE["excess"]
            # At least three unexpected votes must contribute to a crossing.
            increment = (
                min(1.0, log(alt / nominal)) if case.first == 3 else log((1 - alt) / (1 - nominal))
            )
            self.excess = max(0.0, self.excess + increment)
        else:
            alt = nominal - p * se * RULE["miss"]
            increment = (
                log(alt / nominal) if case.first == 3 else min(1.0, log((1 - alt) / (1 - nominal)))
            )
            self.deficit = max(0.0, self.deficit + increment)
        if self.count >= RULE["minimum"] and max(self.excess, self.deficit) >= RULE["alarm"]:
            self.alarm_at = step


def lower_probability(p, rates, positive=True, repeat=False, first_positive=True):
    """Lower F posterior over a small contamination set and uncertain dependence."""
    se, fp = rates
    eps = RULE["contamination"]
    # Bound likelihoods in the direction least favorable to F.
    if positive:
        adverse = se * (1 - eps), fp + (1 - fp) * eps * RULE["excess"]
    else:
        adverse = se + (1 - se) * eps, fp * (1 - eps)
    independent = posterior(p, adverse, positive)
    if repeat:
        return min(independent, posterior(p, adverse, positive, RULE["copy"], first_positive))
    return independent


def pool_for(pool, monitors):
    active = {r: v for r, v in pool.items() if monitors[r].alarm_at is None}
    return active or pool


def audits(cases, readers, monitors, graphs, mode):
    """Rank second opinions using observed evidence only."""
    negative = Counter(c.key for c in cases if c.first not in (3, 4))
    positive = Counter(c.key for c in cases if c.first == 3)
    for j, c in enumerate(cases):
        if c.first == 4:
            continue
        base = graphs[c.key]["base"][c.node]
        if mode == "lock_v" and base == 2:
            c.accepted = False
            continue
        pool = readers[stratum(base)]
        eligible = {r: v for r, v in pool.items() if r != c.reader and monitors[r].alarm_at is None}
        p = c.score
        if c.first == 3:
            if negative[c.key] < RULE["negatives"]:
                continue
            # A very weak V override needs corroboration even when no slot remains.
            if mode != "audit" and base == 2 and p < 0.5:
                c.accepted = False
            limit = (0.7 if base == 2 else 0.6) if mode in ROTATING else (0.8 if base == 2 else 0.7)
            if p >= limit:
                continue
        elif base == 2 and (mode != "supported" or positive[c.key] < 2):
            continue
        if not eligible:
            continue
        other = choose(eligible, p)
        se, fp = eligible[other]
        if c.first == 3:
            gain = (1 - p) * (1 - fp) - p * (1 - se)
            if base == 2:
                gain *= 2
        else:
            if lower_probability(p, eligible[other], True, True, False) < (
                0.85 if base == 2 else RULE["split"]
            ):
                continue
            gain = p * se - (1 - p) * fp
        if gain > 0:
            yield -gain, j, c, other


def guarded_queue(streams, graphs, predict, budget, readers, cases, monitors, mode="guarded"):
    """Reserve primary access, then spend only remaining capacity on second reads."""
    if mode not in (*MODES, "rotate", *ROTATING) or cases or monitors or not streams:
        raise ValueError("Invalid queue state")
    monitors.update({r: DiverseMonitor() if mode in ROTATING else Monitor() for r in readers["nv"]})
    queue = schedule(streams, budget)
    pending = next(queue, None)
    histories = {k: () for k in streams}
    while pending is not None:
        k, i = pending
        group = stratum(graphs[k]["base"][i])
        p = predict(k, histories[k], i)
        pool = readers[group]
        active = pool_for(pool, monitors)
        if mode == "rotate" or mode in ROTATING:
            first = sorted(active)[len(cases) % len(active)]
        else:
            first = choose(active, p)
        c = Case(k, i, p, first)
        cases.append(c)
        y = yield c, first, 1
        if y not in range(6):
            raise ValueError("Invalid first vote")
        c.first = y
        c.accepted = y == 3
        if y != 4:
            c.score = lower_probability(p, pool[first], y == 3)
        if mode in ROTATING:
            if mode != "matched" and (
                mode != "screened" or p >= 0.6 or any(v not in (3, 4) for _, v in histories[k])
            ):
                monitors[first].observe_case(c, pool[first], len(cases))
        elif mode not in ("static", "rotate"):
            monitors[first].observe(p, pool[first], y, len(cases))
        histories[k] += ((i, y),)
        try:
            pending = queue.send(y)
        except StopIteration:
            pending = None

    # Materialize all safety checks even if no audit budget remains.
    ordered = sorted(audits(cases, readers, monitors, graphs, mode))
    for _, _, c, other in ordered[: budget - len(cases)]:
        c.other = other
        c.accepted = False
        label = yield c, other, 2
        if label not in range(6):
            raise ValueError("Invalid second vote")
        c.second = label
        if label == 4:
            continue
        base = graphs[c.key]["base"][c.node]
        rates = readers[stratum(base)][other]
        c.score = lower_probability(c.score, rates, label == 3, True, c.first == 3)
        if c.first == label == 3:
            c.accepted = c.score >= 0.5
        elif base != 2 and 3 in (c.first, label):
            c.accepted = c.score >= RULE["split"]
        elif mode == "supported" and base == 2 and label == 3:
            c.accepted = c.score >= 0.85
