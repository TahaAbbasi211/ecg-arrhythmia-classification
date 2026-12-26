"""Sparse two-expert V/F router. No patient IDs or annotations enter inference."""

import numpy as np
from scipy.special import expit
from src.vft_decision import blend, revise

VARIANTS = ("moe", "no_guard", "point", "no_floor", "rate_only", "consensus", "average")


def inputs(vf, t1, t2, c1, c2, rules):
    """Apply the original expert policies before routing. Use only V/F calls."""
    base = vf.argmax(1)
    if not np.isin(base, [2, 3]).all():
        raise ValueError("Only V/F calls may be routed")
    t_rule, c_rule = rules
    t_score = (np.asarray(t1, float) + t2) * 0.5
    hybrid = revise(vf, t_score, t_rule)
    # Allow the router to consider additional F proposals at equal odds.
    t = revise(vf, t_score, (t_rule[0], 0.5, t_rule[2]))
    ca, cb = (revise(vf, p, c_rule) for p in (c1, c2))
    c = np.where(ca == cb, ca, base)
    u, v = [blend(p, vf, t_rule[2]) for p in (t1, t2)]
    w, x = [blend(p, vf, c_rule[2]) for p in (c1, c2)]
    parent = vf[:, 3] / vf[:, 2:4].sum(1)
    # Express each score as support for the label proposed by the Transformer.
    sign = np.where(t == 3, 1.0, -1.0)
    features = np.column_stack(
        (
            sign,
            sign * (2 * parent - 1),
            sign * (2 * blend(t_score, vf, t_rule[2]) - 1),
            sign * (w + x - 1),
            abs(u - v),
            abs(w - x),
        )
    )
    average = revise(vf, 0.5 * t_score + 0.25 * (np.asarray(c1, float) + c2), t_rule)
    return dict(
        base=base, hybrid=hybrid, t=t, c=c, features=features, average=average, parent_f=vf[:, 3]
    )


def route(data, fs, gate):
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid input sample rate")
    base, t, c = (data[k] for k in ("base", "t", "c"))
    conflict = t != c
    x = data["features"][conflict]
    weights = np.asarray(gate["weights"])
    if (
        weights.ndim != 2
        or not len(weights)
        or weights.shape[1] != x.shape[1] + 1
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Invalid router weights")
    estimates = expit(x @ weights[:, 1:].T + weights[:, 0])
    # The models propose opposite labels. Convert T-win scores to F support.
    estimates = np.where(t[conflict, None] == 3, estimates, 1 - estimates)
    low, mid, high = np.quantile(estimates, gate["quantiles"], axis=1)
    # With sparse native sampling, use the conservative expert for V proposals.
    # Require consensus before adding F in this regime.
    sparse = 2 * fs < gate["target_hz"]
    consensus = np.where(conflict, base, t)

    def select(score, floor):
        out = consensus.copy()
        allowed = (base[conflict] == 3) | (data["parent_f"][conflict] >= floor)
        out[conflict] = np.where((score >= gate["cut"]) & allowed, 3, 2)
        return out

    blind = select(high, gate["floor"])
    moe = blind.copy()
    source = np.full(len(base), "agree", dtype="<U12")
    source[conflict] = np.where(blind[conflict] == t[conflict], "transformer", "contrastive")
    if sparse:
        # Use the original Transformer cutoff here, even on expanded proposals.
        veto = (base == 2) & (c == 3) & (data["hybrid"] != 3)
        moe = c.copy()
        moe[veto] = base[veto]
        source[conflict] = "guard_C"
        source[veto] = "guard_V"
    variants = dict(
        moe=moe,
        no_guard=blind,
        point=select(mid, gate["floor"]),
        no_floor=select(high, 0),
        rate_only=c if sparse else data["hybrid"],
        consensus=consensus,
        average=data["average"],
    )
    if any(not np.isin(pred, [2, 3]).all() for pred in variants.values()):
        raise ValueError("Invalid V/F decision")
    return variants, dict(
        source=source, disputed=np.flatnonzero(conflict), low=low, median=mid, high=high
    )
