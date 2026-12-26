"""Sequential, label-budgeted review of the early recording, with patient-local self-training."""

import numpy as np
from src.shot_policy import unit, NAMES, annotations

BUDGETS = (5, 10, 15)
INTERMEDIATE = (0.6, 0.1, 0.9, 0.05)
STRATEGIES = ("active", "greedy", "uncertain", "uniform")
ENCODERS = tuple(k for k in NAMES if k != "supervised")


def waveform(x):
    return unit(x[:, 150:].reshape(len(x), 2, 64)[:, :, :32])


class Review:
    """A pool contains calibration inputs only. Unknown labels never enter this object."""

    def __init__(self, x, z, prior, valid, rank):
        n = len(prior)
        if (
            x.shape != (n, 278)
            or prior.shape != (n,)
            or valid.shape != (n,)
            or valid.dtype != bool
            or rank.shape != (n, 2)
        ):
            raise ValueError("Invalid review alignment")
        if (
            not np.isin(prior, [0, 1, 2, 3, 4, 6]).all()
            or not np.isfinite(x).all()
            or not ((rank >= 0) & (rank <= 1)).all()
        ):
            raise ValueError("Invalid prior or score")
        if set(z) != set(NAMES) or any(
            t.shape != (n, 32) or not np.isfinite(t).all() for t in z.values()
        ):
            raise ValueError("Invalid encoder outputs")
        self.prior = prior
        self.valid = valid
        self.rank = rank
        self.w = waveform(x)
        self.z = unit(np.column_stack([z[k] for k in ENCODERS]))
        self.base = 0.75 * rank.mean(1) + 0.25 * (prior == 3)
        self.disagree = abs(rank[:, 0] - rank[:, 1])
        self.labels = np.full(n, -1, int)
        self.history = []
        self.closest = np.zeros(n)
        self.pos = np.zeros(n)
        self.neg = np.zeros(n)
        self.uniform = np.random.default_rng(42).permutation(np.flatnonzero(valid))

    def observe(self, index, label):
        if (
            not isinstance(index, (int, np.integer))
            or not 0 <= index < len(self.prior)
            or not self.valid[index]
            or self.labels[index] >= 0
            or not isinstance(label, (int, np.integer))
            or label not in range(6)
            or len(self.history) >= 15
        ):
            raise ValueError("Invalid, repeated or excess review")
        self.labels[index] = label
        self.history.append(index)
        wave = np.einsum("ild,ld->il", self.w, self.w[index]).min(1)
        affinity = 0.5 * wave + 0.5 * (self.z @ self.z[index])
        self.closest = np.maximum(self.closest, affinity)
        similarity = np.exp(12 * (np.minimum(affinity, 1) - 1))
        if label == 3:
            self.pos = np.maximum(self.pos, similarity)
        else:
            self.neg = np.maximum(self.neg, similarity)

    def posterior(self):
        return (self.base + 2 * self.pos) / (1 + 2 * (self.pos + self.neg))

    def next(self, strategy="active"):
        if strategy not in STRATEGIES:
            raise ValueError("Unknown sampling policy")
        t = len(self.history)
        use = self.valid & (self.labels < 0)
        if t >= 15 or not use.any():
            return None
        if strategy == "uniform":
            return int(next(i for i in self.uniform if use[i]))
        p = self.posterior()
        # Gini uncertainty of an uncalibrated binary score plus ranker disagreement.
        uncertainty = 4 * p * (1 - p) + 0.35 * self.disagree
        diversity = 1 - self.closest.clip(0, 1)
        if strategy == "uncertain":
            score = uncertainty + 0.15 * diversity
        elif t == 0 or (t in (4, 9) and not (self.labels == 0).any()):
            # A typical N provides a verified negative anchor.
            candidates = use & (self.prior == 0)
            if candidates.any():
                use = candidates
            score = self.z @ unit(self.z[use].mean(0)) - p
        elif t == 2 and (use & (self.prior == 2)).any():
            use &= self.prior == 2
            score = self.z @ unit(self.z[use].mean(0)) - p
        else:
            explore = strategy == "active" and t in (3, 6, 8, 11, 13)
            if explore:
                score = uncertainty + 0.25 * diversity + 0.2 * self.base
            else:
                score = 0.55 * self.base + 0.45 * p + 0.22 * diversity - 0.25 * self.neg
                if t in (4, 7, 10, 14) and (use & (self.prior == 0)).any():
                    use &= self.prior == 0
        return int(np.argmax(np.where(use, score, -np.inf)))

    def pseudo(self):
        """One round of self-training, anchored to reviewed F and N only."""
        free = self.valid & (self.labels < 0)
        if not (self.labels == 3).any() or not (self.labels == 0).any():
            return {}
        p = self.posterior()
        masks = {
            3: free & (p >= 0.85) & (self.pos >= 0.45) & (self.neg < 0.05) & (self.rank.min(1) >= 0.6),
            0: free
            & (self.prior == 0)
            & (p <= 0.02)
            & (self.neg >= 0.5)
            & (self.pos < 0.01)
            & (self.rank.max(1) <= 0.05),
        }
        out = {}
        for c, mask in masks.items():
            ids = np.flatnonzero(mask)
            confidence = p[ids] if c == 3 else 1 - p[ids]
            out[c] = ids[np.argsort(-confidence, kind="stable")[:16]]
        return out


def review_sequence(pool, peaks, reviewed, budget):
    """Replay ordered answers and return the next candidate, or None when complete."""
    if budget not in BUDGETS or len(reviewed) > budget or pool.history:
        raise ValueError("Invalid active review budget or state")
    labels = annotations(peaks, reviewed, pool.valid)
    for peak, _ in reviewed:
        i = pool.next()
        if i is None or peaks[i] != peak:
            raise ValueError("Answer does not match the next requested peak")
        pool.observe(i, labels[i])
    return pool.next() if len(reviewed) < budget else None


def features(review, x, z, prior, valid, begin, semi=True, exemplar=False):
    """Build query scores without query labels. Pseudo-labels can move but never create anchors."""
    n = len(prior)
    if begin != min(n, len(review.labels) + 3) or x.shape != (n, 278) or valid.shape != (n,):
        raise ValueError("Invalid query split")
    if set(z) != set(NAMES) or any(v.shape != (n, 32) for v in z.values()):
        raise ValueError("Invalid representation layout")
    ids = {c: np.flatnonzero(review.labels == c) for c in (0, 2, 3)}
    pseudo = review.pseudo() if semi else {}
    index = np.flatnonzero(valid & (prior == 0) & (np.arange(n) >= begin))
    if not len(ids[0]) or not len(ids[3]):
        index = index[:0]
    out = dict(index=index, propagated=[len(pseudo.get(c, [])) for c in (0, 3)])
    if not len(index):
        for key in ("similarity", "margin", "shape", "contrast"):
            out[key] = np.empty(0)
        return out
    w = waveform(x[index])

    def match(c):
        return np.einsum("qld,nld->qnl", w, review.w[ids[c]]).min(2)

    matches = match(3)
    best = matches.argmax(1)
    out["shape"] = matches.max(1)
    out["contrast"] = out["shape"] - match(0).max(1)
    if exemplar and len(ids[2]):
        out["contrast"] = np.minimum(out["contrast"], out["shape"] - match(2).max(1))
    sims = []
    for name in ENCODERS:
        v = z[name]
        centers = []
        for c in (0, 2, 3):
            if not len(ids[c]):
                centers.append(np.zeros(v.shape[1], v.dtype))
                continue
            center = v[ids[c]] if exemplar and c == 3 else v[ids[c]].mean(0)
            if len(pseudo.get(c, [])):
                center = 0.75 * center + 0.25 * v[pseudo[c]].mean(0)
            centers.extend(np.atleast_2d(unit(center)))
        sim = v[index] @ np.stack(centers).T
        if exemplar:
            sim[:, 2] = sim[np.arange(len(index)), best + 2]
            sim = sim[:, :3]
        if not len(ids[2]):
            sim[:, 1] = -1
        sims.append(sim)
    sims = np.stack(sims)
    f = sims[:, :, 2]
    margin = f - sims[:, :, :2].max(2)
    out.update(similarity=f.min(0), margin=margin.min(0))
    return out


def consensus(semi, verified):
    """Use the lower evidence with and without pseudo-labels at each query beat."""
    if not np.array_equal(semi["index"], verified["index"]):
        raise ValueError("Mismatched queries")
    out = semi.copy()
    for k in ("similarity", "margin", "shape", "contrast"):
        out[k] = np.minimum(semi[k], verified[k])
    return out


def choose(v, rule, cap=3):
    sim, margin, shape, contrast = rule
    if not all(-1 <= a <= 1 for a in rule) or cap < 1:
        raise ValueError("Invalid decision rule")
    keep = (
        (v["similarity"] >= sim)
        & (v["margin"] >= margin)
        & (v["shape"] >= shape)
        & (v["contrast"] >= contrast)
    )
    ids = np.flatnonzero(keep)
    score = v["similarity"][ids] + v["shape"][ids] + 0.25 * v["margin"][ids]
    return v["index"][ids[np.argsort(-score, kind="stable")[:cap]]]
