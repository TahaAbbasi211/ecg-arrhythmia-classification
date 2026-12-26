"""Count every referral as an unresolved event. Keep the existing X and missed columns."""

import numpy as np
from scripts.vft_metrics import summary
from scripts.r_report import interval
from src.research import CFG


def reviewed(before, referrals):
    if before.shape[-2:] != (6, 6) or referrals.shape != before.shape[:-1]:
        raise ValueError("Invalid referral counts")
    if (referrals < 0).any() or (referrals > before[..., 3]).any():
        raise ValueError("Only prior F calls can enter review")
    after = np.concatenate((before, referrals[..., None]), axis=-1)
    after[..., 3] -= referrals
    np.testing.assert_array_equal(before.sum(-1), after.sum(-1))
    np.testing.assert_array_equal(before[..., :3], after[..., :3])
    return after


def measure(before, referrals):
    after = reviewed(before, referrals)
    a, b = summary(before), summary(after)
    if any(a[k] != b[k] for k in "NSV"):
        raise ValueError("Protected metrics changed")
    return dict(
        F=b["F"],
        review=int(referrals.sum()),
        lost=int(referrals[3]),
        false_alerts_removed=int(referrals.sum() - referrals[3]),
        by_truth=referrals,
    )


def paired(before, refs):
    after = reviewed(before, refs)

    def f1(cm):
        tp = cm[:, 3, 3]
        n = cm[:, 3].sum(1)
        return np.divide(2 * tp, n + cm[:, :, 3].sum(1), out=np.full(len(n), np.nan), where=n > 0)

    idx = np.random.default_rng(CFG["seed"]).integers(len(refs), size=(CFG["bootstrap"], len(refs)))
    a, b = before[idx].sum(1), after[idx].sum(1)
    return dict(
        delta_F_f1=interval(f1(b) - f1(a)),
        lost=interval(refs[idx, 3].sum(1)),
        removed=interval((refs.sum(1) - refs[:, 3])[idx].sum(1)),
    )
