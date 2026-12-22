"""NSV macro metrics and explicit missing event accounting."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def ratio(a, b):
    return float(a / b) if b else None


def mean(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def matrix(y, p, n=4):
    return np.bincount(np.asarray(y, int) * n + np.asarray(p, int), minlength=n * n).reshape(n, n)


def metrics(cm, hours=None):
    total = cm.sum()
    r, c = cm.sum(1), cm.sum(0)
    correct = cm.trace()
    data = {}
    for i, label in enumerate("NSVF"):
        tp = cm[i, i]
        fp, fn = c[i] - tp, r[i] - tp
        data[label] = dict(
            support=int(r[i]),
            precision=ratio(tp, c[i]),
            recall=ratio(tp, r[i]),
            specificity=ratio(total - r[i] - fp, total - r[i]),
            f1=ratio(2 * tp, r[i] + c[i]),
            fp_per_hour=ratio(fp, hours),
            fn_per_hour=ratio(fn, hours),
        )
    macro = {
        f"macro_{k}": mean(data[label][k] for label in "NSV") for k in ("precision", "recall", "f1")
    }
    t = float(total)
    diff = t * correct - float(r @ c)
    return dict(
        cm=cm.tolist(),
        events=int(total),
        accuracy=ratio(correct, total),
        **macro,
        balanced_accuracy=macro["macro_recall"],
        weighted_f1=ratio(sum(v["support"] * (v["f1"] or 0) for v in data.values()), r[:4].sum()),
        mcc=ratio(diff, np.sqrt((t * t - r @ r) * (t * t - c @ c))),
        kappa=ratio(diff, t * t - r @ c),
        classes=data,
    )


def curves(y, scores):
    out = {}
    for i, k in enumerate("NSV"):
        positive = y == i
        out[k] = (
            dict(
                roc_auc=float(roc_auc_score(positive, scores[:, i])),
                average_precision=float(average_precision_score(positive, scores[:, i])),
            )
            if 0 < positive.sum() < len(y)
            else None
        )
    return out


def bootstrap(cms, count, seed):
    rand = np.random.default_rng(seed)
    sums = np.array(cms)[rand.integers(len(cms), size=(count, len(cms)))].sum(1)
    diag = sums.diagonal(axis1=1, axis2=2)
    denom = sums.sum(1) + sums.sum(2)
    f = np.divide(2.0 * diag, denom, out=np.full(diag.shape, np.nan), where=denom > 0)
    values = dict(
        accuracy=diag.sum(1) / sums.sum((1, 2)), macro_f1=np.nanmean(f[:, :3], 1), s_f1=f[:, 1]
    )
    return {
        k: dict(
            interval=np.nanpercentile(v, [2.5, 97.5]).tolist() if np.isfinite(v).any() else None,
            valid=int(np.isfinite(v).sum()),
        )
        for k, v in values.items()
    }
