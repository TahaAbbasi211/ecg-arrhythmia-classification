"""Budgeted, reader-specific F confirmation for offline research."""

from dataclasses import dataclass
from math import isfinite
import re

from scipy.special import expit
from src.bandit_review import schedule


def stratum(base):
    if base not in (0, 2, 4, 6):
        raise ValueError("Ineligible original decision")
    return "nv" if base in (0, 2) else "other"


def reliability(rows):
    """Beta(1,1) posterior predictive rates from independently adjudicated counts."""
    readers = {}
    for reader, group, tp, fn, fp, tn in rows:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", reader) or group not in ("nv", "other"):
            raise ValueError("Invalid reader or stratum")
        if any(type(n) is not int or n < 0 for n in (tp, fn, fp, tn)) or not (tp + fn and fp + tn):
            raise ValueError("Need audited F and non-F examples")
        bucket = readers.setdefault(group, {})
        if reader in bucket:
            raise ValueError("Duplicate reader audit")
        bucket[reader] = ((tp + 1) / (tp + fn + 2), (fp + 1) / (fp + tn + 2))
    if len(readers.get("nv", {})) < 2 or readers["nv"].keys() != readers.get("other", {}).keys():
        raise ValueError("Need at least two distinct readers with both strata")
    return readers


def posterior(prior, rates, positive=True, copy=0.0):
    """For a repeat following F, copying makes a matching vote less informative."""
    se, fp = rates
    if not all(0 < x < 1 for x in (prior, se, fp)) or not 0 <= copy < 1:
        raise ValueError("Invalid probability")
    a, b = (copy + (1 - copy) * x for x in (se, fp))
    if not positive:
        a, b = 1 - a, 1 - b
    return prior * a / (prior * a + (1 - prior) * b)


def choose(pool, p, exclude=None):
    """Minimize expected binary mistakes, breaking ties by pseudonym."""

    def loss(reader):
        se, fp = pool[reader]
        return p * (1 - se) + (1 - p) * fp, reader

    return min((r for r in pool if r != exclude), key=loss)


def covariates(x, priority, n, hits):
    return [*x[8:12], x[14], priority, n / 6, hits / max(1, n), float(hits > 0)]


def probability(row, model):
    logit = model["intercept"] + sum(a * b for a, b in zip(row, model["coef"], strict=True))
    if not isfinite(logit):
        raise ValueError("Invalid prior")
    return min(0.995, max(0.005, float(expit(logit))))


@dataclass
class Case:
    key: str
    node: int
    prior: float
    reader: str
    first: int | None = None
    other: str | None = None
    second: int | None = None
    score: float | None = None
    accepted: bool = False


def route(streams, graphs, predict, budget, readers, rule, cases, mode="adaptive"):
    """Yield (case, reader, stage). Only completed cases can change a decision."""
    if mode not in ("adaptive", "deferred", "single") or cases or not streams:
        raise ValueError("Invalid routing request")
    copy = rule["copy"]
    if not 0 <= copy < 1:
        raise ValueError("Invalid dependence")
    queue = schedule(streams, budget)
    pending = next(queue, None)
    used = immediate = 0
    history = {k: [] for k in streams}
    reserve = 2 * len(streams)
    backlog = []

    def confirm(case, pool, other):
        case.other = other
        case.accepted = False
        label = yield case, other, 2
        if label not in range(6):
            raise ValueError("Invalid second label")
        case.second = label
        if label != 4:
            case.score = posterior(case.score, pool[other], label == 3, copy)
        case.accepted = label == 3 and case.score >= rule["consensus"]

    while pending is not None and used < budget:
        k, i = pending
        h = history[k]
        pool = readers[stratum(graphs[k]["base"][i])]
        p = predict(k, tuple(h), i)
        first = choose(pool, p)
        case = Case(k, i, p, first)
        cases.append(case)
        y = yield case, first, 1
        if y not in range(6):
            raise ValueError("Invalid first label")
        case.first = y
        used += 1
        reserve -= int(len(h) < 2)
        if y != 4:
            case.score = posterior(p, pool[first], y == 3)
        if y == 3:
            case.accepted = True
            if mode != "single":
                other = choose(pool, case.score, first)
                se, fp = pool[other]
                # Expected false confirmations avoided minus true recoveries lost.
                gain = (1 - copy) * ((1 - case.score) * (1 - fp) - case.score * (1 - se))
                if gain > 0 and case.score < rule["audit"]:
                    if (
                        mode == "adaptive"
                        and case.score < rule["urgent"]
                        and immediate < budget // rule["per_reads"]
                        and budget - used > reserve
                    ):
                        yield from confirm(case, pool, other)
                        used += 1
                        immediate += 1
                        if not case.accepted:
                            y = 4
                    else:
                        backlog.append((-gain, len(cases), case, pool, other))
        h.append((i, y))
        if used == budget:
            break
        try:
            pending = queue.send(y)
        except StopIteration:
            pending = None

    # Post-queue corrections cannot retroactively influence the acquisition history.
    for _, _, case, pool, other in sorted(backlog):
        if used == budget:
            break
        yield from confirm(case, pool, other)
        used += 1
