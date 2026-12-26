"""Review flags count false positives from unmatched detections and false negatives from misses."""

import numpy as np
from sklearn.metrics import average_precision_score
from src.metrics import ratio


def flag_metrics(y, flags, missed=0):
    counts = np.bincount(y[flags], minlength=6)
    tp = int(counts[3])
    positives = int((y == 3).sum() + missed)
    selected = int(counts.sum() - counts[4])
    return dict(
        support=positives,
        flagged=selected,
        true=tp,
        precision=ratio(tp, selected),
        recall=ratio(tp, positives),
        f1=ratio(2 * tp, selected + positives),
        by_truth=counts,
    )


def compare(y, scores, vf, thresholds, missed):
    ok = y != 4
    result = dict(previous=flag_metrics(y, vf.argmax(1) == 3, missed))
    for k, p in scores.items():
        row = flag_metrics(y, p >= thresholds[k], missed)
        row["ap"] = average_precision_score(y[ok] == 3, p[ok]) if (y == 3).any() else None
        result[k] = row
    return result


def combine(vf, models):
    return dict(vf=vf[:, 3], **models, combined=np.sqrt(models["qrs"] * models["mined"]))


def changes(proposal, vf, fscore, limit):
    from src.vf_guard import accept

    if (
        not np.isfinite(fscore).all()
        or fscore.shape != proposal.shape
        or not ((fscore >= 0) & (fscore <= 1)).all()
    ):
        raise ValueError("Invalid fusion scores")
    previous = accept(proposal, vf, 0.99, 0.001)
    broader = accept(proposal, vf, 0.99, 0.005)
    return dict(previous=previous, unscreened=broader, screened=previous | (broader & (fscore <= limit)))
