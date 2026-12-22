import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
from src.calibration import temperature, reliability, selective
from src.research import REPORT, RUN, fit, save, CFG
from src.grouped import folds
from threadpoolctl import threadpool_limits

if __name__ == "__main__":
    d = np.load(RUN / "dev.npz")
    x, y, g = [d[k] for k in ("x", "y", "g")]
    groups = [b for a, b in folds(y, g, CFG["folds"])]
    test, cal = [v[y[v] < 3] for v in groups[:2]]
    train = np.concatenate(groups[2:])
    with threadpool_limits(2):
        model = fit(x[train], y[train])
        pc = model.predict_proba(x[cal])
        p = model.predict_proba(x[test])

    def objective(t):
        return -np.log(temperature(pc, t)[np.arange(len(cal)), y[cal]].clip(1e-15)).mean()

    t = minimize_scalar(objective, bounds=(0.2, 5), method="bounded").x
    out = dict(temperature=t, partitions=[np.unique(g[i]) for i in [train, cal, test]])
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    for name, q in [("raw", p), ("scaled", temperature(p, t))]:
        out[name] = reliability(y[test], q)
        out[name]["patients"] = {
            str(k): reliability(y[test][g[test] == k], q[g[test] == k])["brier"]
            for k in np.unique(g[test])
        }
        _, confidence, frequency = zip(*out[name]["top"]["bins"])
        ax.plot(confidence, frequency, "o-", label=name)
    ax.legend()
    ax.set(
        xlabel="Mean top estimate",
        ylabel="Observed fraction correct",
        title="DS1 held-out patients · N/S/V",
    )
    fig.savefig(REPORT / "reliability.svg")
    scores = p * np.array(CFG["weights"][:3])
    scores /= scores.sum(1, keepdims=True)
    out["selective"] = {str(v): selective(y[test], scores, v) for v in [0, 0.15, 0.4, 0.7]}
    save(REPORT / "calibration.json", out)
