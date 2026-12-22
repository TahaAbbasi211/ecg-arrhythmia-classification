"""DS1-only paired experiments. Run after scripts.grouped."""

import numpy as np
import wfdb
from scipy.ndimage import median_filter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
from src.grouped import folds
from src.metrics import metrics, matrix
from src.research import CFG, REPORT, RUN, fit, save
from src.datasets import spec


def extended(g, beats, rr):
    z = np.empty((len(g), 5))
    for k in np.unique(g):
        m = g == k
        r = rr[m, 0].astype(float)
        med = median_filter(r, size=61)
        mad = median_filter(abs(r - med), size=61)
        b = beats[m]
        local = median_filter(b[:, 10:70:5], size=(31, 1))
        scale = np.maximum(1e-8, np.ptp(b, axis=1))
        z[m] = np.column_stack(
            [
                r / med,
                mad / med,
                np.diff(r, prepend=r[0]) / med,
                np.abs(np.diff(b[:, 60:120])).max(1) / scale,
                np.abs(b[:, 10:70:5] - local).mean(1) / scale,
            ]
        )
    return z


def analysis(y, p, g, x, pos, beats):
    sub = np.empty(len(y), dtype="U1")
    for record in np.unique(g):
        a = wfdb.rdann(str(spec("mitdb")["path"]) + "/" + str(record), "atr")
        lookup = dict(zip(a.sample, a.symbol))
        sub[g == record] = [lookup[i] for i in pos[g == record]]
    scores = p * [1, 0.25, 0.5]
    scores /= scores.sum(1, keepdims=True)
    pred = scores.argmax(1)
    summary = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, (name, m) in zip(
        axes.flat,
        {
            "S to N": (y == 1) & (pred == 0),
            "S to V": (y == 1) & (pred == 2),
            "False S": (y != 1) & (pred == 1),
            "True S": (y == 1) & (pred == 1),
        }.items(),
    ):
        if not m.any():
            continue
        keys, counts = np.unique(sub[m], return_counts=True)
        i = np.flatnonzero(m)[np.argsort(scores[m, 1])[m.sum() // 2]]
        summary[name] = dict(
            count=m.sum(),
            subtypes=dict(zip(keys, counts)),
            example=[g[i], pos[i]],
            quartiles=np.percentile(
                np.column_stack([scores[m, 1], x[m, 3], x[m, 66], x[m, 68]]), [25, 50, 75], axis=0
            ),
        )
        ax.plot((np.arange(200) - 90) / 0.36, beats[i], color="#156b75")
        ax.set(
            title=f"{name} · {g[i]} / {pos[i]}", xlabel="Time from annotation (ms)", ylabel="Filtered mV"
        )
    fig.savefig(REPORT / "s-errors.svg")
    summary["records"] = {str(k): matrix(y[g == k], pred[g == k]) for k in np.unique(g)}
    save(REPORT / "errors.json", summary)


def summarize(outputs, x, y, g, b, pos):
    p = np.load(RUN / "oof.npy")
    for w in [0.1, 0.25, 1.0]:
        outputs[f"S_{w}"] = metrics(matrix(y, (p * [1, w, 0.5]).argmax(1)))
    save(REPORT / "classical.json", outputs)
    analysis(y, p, g, x, pos, b)


if __name__ == "__main__":
    d = np.load(RUN / "dev.npz")
    x, y, g, b, rr, pos = [d[k] for k in ("x", "y", "g", "beats", "rr", "pos")]
    outputs = {}
    with threadpool_limits(2):
        for name, f in [
            ("logistic", x),
            ("expanded", np.column_stack([x, extended(g, b, rr)])),
            ("without_template_pt", x[:, :66]),
        ]:
            p = np.zeros((len(y), 3))
            for tr, va in folds(y, g, CFG["folds"]):
                t = tr[y[tr] < 3]
                if name == "logistic":
                    model = make_pipeline(
                        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=600)
                    ).fit(f[t], y[t])
                else:
                    model = fit(f[tr], y[tr])
                p[va] = model.predict_proba(f[va])
            outputs[name] = metrics(matrix(y, (p * [1, 0.25, 0.5]).argmax(1)))
            print(name, outputs[name]["macro_f1"], flush=True)
            save(REPORT / "classical.json", outputs)
    summarize(outputs, x, y, g, b, pos)
