"""Fix drift experiments before running the retrospective replays."""

from scripts.rc_report import settings
from scripts.cr_report import frozen
from scripts.verify_assets import digest
from src.reviewer_drift import RULE, MODES
from src.research import REPORT, save


def protocol():
    settings()
    parent = frozen()[0]
    return dict(
        parent=digest(REPORT / "rc-summary.json"),
        prior=digest(REPORT / "rc-frozen.json"),
        rule=RULE,
        modes=["conservative", "residual2", "rotate", *MODES],
        budgets=parent["budgets"],
        seed=parent["seed"],
        draws=256,
        scenarios={
            "perfect": ["perfect", "perfect", 0, False],
            "moderate": ["moderate", "moderate", 0, False],
            "correlated": ["correlated", "correlated", 0, False],
            "abrupt": ["moderate", "fatigue", 0.35, False],
            "gradual": ["moderate", "fatigue", 0.20, True],
            "shared": ["moderate", "stress", 0.35, False],
            "reversal": ["specialists", "swapped", 0.35, False],
        },
        fatigue_a=[0.25, 0.14, 0],
        repeat=["moderate", "abrupt", "gradual"],
        repeat_draws=256,
    )


if __name__ == "__main__":
    save(REPORT / "rd-frozen.json", protocol())
