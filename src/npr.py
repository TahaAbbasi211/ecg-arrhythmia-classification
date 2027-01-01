"""Cross-patient normal and ventricular matches and uncertainty of rhythm scores."""

import numpy as np
from src.npr_features import LOCAL
from src.lqr import retrieve
from src.lqr_policy import model_score

FIELDS = LOCAL + ["other_v", "third_v", "other_n", "third_n"]
TASKS = ("beat", "normal", "supraventricular", "ventricular")


def features(x, d, patient, bank):
    # Reuse the distinct-donor search. The comparator bank here contains
    # only confirmed N, never S, artifacts or unscored beats.
    if len(x) != len(d) or x.ndim != 2 or x.shape[1] != len(LOCAL):
        raise ValueError("Invalid feature grid")
    lookup = {"negative": bank["normal"], "ventricular": bank["ventricular"]}
    return np.column_stack([x, retrieve(d, patient, lookup)])


def predict(x, models):
    if x.ndim != 2 or x.shape[1] != len(FIELDS) or not np.isfinite(x).all():
        raise ValueError("Invalid model inputs")
    return np.stack([np.column_stack([model_score(x, m[k]) for k in TASKS]) for m in models])


def confidence(z):
    if z.ndim != 3 or z.shape[0] < 2 or z.shape[2] != len(TASKS) or not np.isfinite(z).all():
        raise ValueError("Invalid ensemble")
    # Conservative logit margins, not posterior probabilities.
    return z.mean(0), z.std(0)
