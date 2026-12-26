"""Cross-fit the temporal models and fit sigmoid calibrators on held-out logits."""

from itertools import product
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src.temporal_review import TARGETS, design, predict, select
from src.research import REPORT, save
from scripts.tcp_data import archive, read
from scripts.tcp_fetch import FILE
from scripts.verify_assets import digest

MODES = ("full", "no_context", "no_proto", "static", "unweighted")
GRID = (
    (0.35, 0.45, 0.55, 0.65, 0.75, 0.85),
    (0.05, 0.1, 0.2, 0.3, 0.4),
    (0.85, 0.90, 0.95, 0.98),
    (0.5, 0.7, 0.85, 0.9),
    (0.0, 0.05, 0.1),
)


def base(x, y, patients, weighted):
    _, ix, count = np.unique(patients, return_inverse=True, return_counts=True)
    w = 1.0 / count[ix] if weighted else np.ones(len(y))
    w /= w.mean()
    mu = np.average(x, axis=0, weights=w)
    sd = np.maximum(np.average((x - mu) ** 2, axis=0, weights=w) ** 0.5, 0.02)
    a = ((x - mu) / sd).clip(-5, 5)
    coef = []
    bias = []
    for c in TARGETS:
        target = y == c
        if not target.any() or target.all():
            coef.append(np.zeros(x.shape[1]))
            bias.append(logit((target.sum() + 1) / (len(target) + 2)))
        else:
            model = LogisticRegression(C=0.08, max_iter=500).fit(a, target, sample_weight=w)
            coef.append(model.coef_[0])
            bias.append(model.intercept_[0])
    return dict(mean=mu, scale=sd, weights=np.stack(coef), bias=bias)


def fit(x, y, patients, fold, weighted):
    oof = np.empty((len(x), 3))
    for f in np.unique(fold):
        test = fold == f
        model = base(x[~test], y[~test], patients[~test], weighted)
        oof[test] = predict(model, x[test], False)
    model = base(x, y, patients, weighted)
    slopes = []
    offsets = []
    for i, c in enumerate(TARGETS):
        logits = logit(oof[:, i].clip(1e-6, 1 - 1e-6))
        cal = LogisticRegression(C=1.0, max_iter=500).fit(logits[:, None], y == c)
        slope = float(cal.coef_[0, 0])
        slopes.append(max(0.0, slope))
        offsets.append(float(cal.intercept_[0]) if slope > 0 else logit((y == c).mean()))
    return dict(model, slopes=slopes, offsets=offsets)


def scores(rows, mode, folds):
    matrix = [design(r["static" if mode == "static" else "data"], mode) for r in rows]
    x = np.vstack(matrix)
    groups = np.repeat([r["key"] for r in rows], list(map(len, matrix)))
    y = np.concatenate([r["y"] for r in rows])
    fold = np.array([folds[key] for key in groups])
    keep = y != 4
    calibrated = np.zeros((len(y), 3))
    raw = calibrated.copy()
    final = None
    for f in [*range(4), None]:
        test = fold == f
        tr = keep & ~test
        if mode == "drop_largest":
            ids, n = np.unique(groups[tr], return_counts=True)
            tr &= groups != ids[n.argmax()]
        model = fit(x[tr], y[tr], groups[tr], fold[tr], mode != "unweighted")
        if f is None:
            final = model
        elif test.any():
            calibrated[test] = predict(model, x[test])
            raw[test] = predict(model, x[test], False)
    cuts = np.cumsum(list(map(len, matrix)))[:-1]
    return final, np.split(calibrated, cuts), np.split(raw, cuts)


def choices(rows, probs):
    options = []
    for rule in product(*GRID):
        gains = []
        for r, p in zip(rows, probs, strict=True):
            if not len(p):
                continue
            changed = select(r["data"], p, rule)
            if any(r["y"][np.searchsorted(r["data"]["ids"], i)] != c for i, c in changed.items()):
                break
            if changed:
                gains.append(len(changed))
        else:
            if gains:
                confidence, ceiling, shape, cos, margin = rule
                options.append(
                    (
                        len(gains),
                        sum(gains) - max(gains),
                        sum(gains),
                        confidence,
                        -ceiling,
                        shape,
                        cos,
                        margin,
                        rule,
                    )
                )
    if not options:
        raise ValueError("No pure rule")
    best = max(options)
    print("grid", len(options), best, flush=True)
    return best[-1], len(options)


def train():
    rows = archive("development")["full"]
    parent = read("al-training")["models"]["primary"]["folds"]
    folds = {k: i for i, r in enumerate(parent[:-1]) for k in r["test"]}
    assert sorted(folds) == sorted(r["key"] for r in rows)
    models = {}
    outputs = {}
    for mode in (*MODES, "drop_largest"):
        model, probs, raw = scores(rows, mode, folds)
        models[mode] = model
        outputs[mode] = probs
        if mode == "full":
            outputs["raw"] = raw
            rule, n = choices(rows, probs)
        print(mode, np.round(model["slopes"], 3), flush=True)
    cfg = dict(
        rule=rule,
        eligible=n,
        grid=GRID,
        models=models,
        folds=folds,
        primary="final_full",
        external=digest(FILE),
        parent=digest(REPORT / "bal-frozen.json"),
    )
    from scripts.tcp_study import evaluate

    result = evaluate(rows, cfg, outputs)
    save(REPORT / "tcp-development.json", dict(full=result))
    save(REPORT / "tcp-frozen.json", cfg)


if __name__ == "__main__":
    with threadpool_limits(1):
        train()
