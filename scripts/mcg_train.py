"""Patient-balanced learning and negative control calibration excluding the index case."""

from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from scripts.mcg_cache import TARGET, dataset
from scripts.verify_assets import digest
from src.mcg_features import consensus, EXTRA
from src.mcg import ROUTES, inputs, candidates
from src.research import REPORT, save


def sources():
    files = [Path(f"src/{k}.py") for k in ("mcg", "mcg_features", "arf", "lav", "lav_features", "arr")]
    files.extend(Path(f"scripts/mcg_{k}.py") for k in ("cache", "train", "data"))
    files.extend(REPORT / f"{k}.json" for k in ("arf-results", "arf-frozen", "lav-bank"))
    return {f.as_posix(): digest(f) for f in files}


def augment(d):
    g = d["patient"]
    extra = {k: np.zeros(len(g)) for k in [*EXTRA, "burden"]}
    for k in np.unique(g):
        ix = g == k
        extra["burden"][ix] = ix.sum()
        for name, value in consensus({n: a[ix] for n, a in d.items()}).items():
            extra[name][ix] = value
    return dict(d, **extra)


def balanced(y, g):
    _, index, n = np.unique(np.char.add(g, y.astype(str)), return_inverse=True, return_counts=True)
    w = 1 / n[index]
    for cls in (0, 1):
        if not (y == cls).any():
            raise ValueError("Missing training class")
        w[y == cls] *= 25 / w[y == cls].sum()
    return w


def train(x, y, g, mask):
    model = LogisticRegression(max_iter=400)
    model.fit(x[mask], y[mask], sample_weight=balanced(y[mask], g[mask]))
    return model


def cutoff(score, mask):
    if not mask.any():
        raise ValueError("No negative controls")
    return (np.ceil(score[mask].max() * 100) + 10) / 100


def fit(d):
    core, paths, _, floor, amp = candidates(d)
    g = d["patient"]
    y = ((d["ref36"] == 2) & (d["ref54"] == 2)).astype(int)
    use = core & (g != TARGET)
    active = paths & (core & (d["fraction"] > floor))[:, None]
    x = inputs(d)
    model = train(x, y, g, use)
    fitted = model.decision_function(x)
    held = fitted.copy()
    # Only the final consensus classifier is refit. Earlier stages are fixed.
    for k in np.unique(g[use]):
        test = use & (g == k)
        held[test] = train(x, y, g, use & ~test).decision_function(x[test])
    # Include candidates below the adaptive fraction gate in the amplitude controls.
    negative = use & (y == 0)
    conservative = np.maximum(held, fitted)
    limits = [cutoff(amp, negative), cutoff(conservative, negative & active[:, 1])]
    selected = (active & (np.column_stack([amp, fitted]) > limits)).any(axis=1)
    if (selected & (y == 0)).any():
        raise ValueError("Unconfirmed development change")
    # Sensitivity to omitting a patient's scores from the fixed control distribution.
    omitted = np.zeros(len(y), bool)
    for k in np.unique(g[use]):
        test = use & (g == k)
        controls = negative & ~test
        reduced = [cutoff(amp, controls), cutoff(conservative, controls & active[:, 1])]
        omitted[test] = (active[test] & (np.column_stack([amp[test], held[test]]) > reduced)).any(axis=1)
    return dict(
        sources=sources(),
        routes=ROUTES,
        excluded=TARGET,
        limits=limits,
        model=dict(coef=model.coef_[0], intercept=float(model.intercept_[0])),
        patients=len(np.unique(g[use])),
        training_counts=np.bincount(y[use], minlength=2),
        positive_patients=len(np.unique(g[use & (y == 1)])),
        negative_patients=[len(np.unique(g[negative])), len(np.unique(g[negative & active[:, 1]]))],
        refit=dict(
            changes=int(omitted.sum()),
            unsafe=int((omitted & (y == 0)).sum()),
            patients=np.unique(g[omitted & (y == 0)]),
        ),
    )


if __name__ == "__main__":
    frozen = fit(augment(dataset()))
    save(REPORT / "mcg-frozen.json", frozen)
    print({k: v for k, v in frozen.items() if k not in ("sources", "model")})
