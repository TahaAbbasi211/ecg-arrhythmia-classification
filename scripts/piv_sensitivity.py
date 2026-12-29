"""Repeat LTSTDB fitting after removing the dominant group in every role."""

from pathlib import Path
import numpy as np
from scipy.special import expit
from scripts.dro_report import read
from scripts.piv_train import collect, transform
from scripts.mar_calibration import evaluate
from scripts.verify_assets import digest
from src.piv import recalibrate, cutoff, eligible
from src.piv_guard import consensus, priority, protected
from src.research import REPORT, save

EXCLUDE = "ltstdb-s3077"


def refit(cfg, excluded):
    if excluded in cfg["protocol"]["fit"] + cfg["protocol"]["score"]:
        raise ValueError("Refit the source metric before excluding a source patient")
    metric = cfg["metrics"]["full"]
    base = cfg["heads"]["full"]
    results = []
    folds = {}
    for key, original in cfg["protocol"]["plans"].items():
        if "test" not in original:
            continue
        plan = {role: [name for name in ids if name != excluded] for role, ids in original.items()}
        data = collect(plan["score"])
        b = np.asarray(base["weights"])
        if data is not None:
            b = recalibrate(transform(data, metric, "full")[0], *data[-2:], base=b)
        risk = collect(plan["risk"])
        if risk is None:
            raise ValueError("No candidates in risk fold")

        def predict(data):
            x, p, m, v, y, u = data
            a, h = transform(data, metric, "full")
            q = expit(a @ b)
            r = eligible(x, m, v, h, q, "full")
            return a, q, r, priority(q, m), consensus(x, m, q, r, h, v)

        _, q, r, s, t = predict(risk)
        first = cutoff(plan["risk"], risk[-1], risk[-2], q, r)
        revised = cutoff(plan["risk"], risk[-1], risk[-2], s, t)
        folds[key] = dict(plan=plan, weights=b, locked=first, revised=revised)
        test = collect(plan["test"])
        if test is None:
            continue
        x, p, m, v, y, u = test
        a, q, r, s, t = predict(test)
        full = expit(a @ base["domains"][key]["weights"])
        grid = dict(x=x, prior=np.full(len(q), 2), keep=np.ones(len(q), bool), idx=np.arange(len(q)))
        _, route = protected(grid, q, np.where(s > revised["limit"], t, 0), first["limit"])
        results.append((p, full, q, y, u, (q > first["limit"]) & (r > 0), route > 0))
    p, full, q, y, u, initial, final = [np.concatenate(v) for v in zip(*results, strict=True)]
    return dict(
        excluded=excluded,
        folds=folds,
        calibration=evaluate(y, u, dict(previous=p, original=full, refit=q)),
        locked=np.bincount(y[initial], minlength=6),
        revised=np.bincount(y[final], minlength=6),
        helped=sorted(set(u[final & (y == 1)].tolist())),
    )


if __name__ == "__main__":
    result = refit(read("piv-frozen"), EXCLUDE)
    paths = [Path("scripts/piv_sensitivity.py"), REPORT / "piv-frozen.json", REPORT / "piv-summary.json"]
    save(
        REPORT / "piv-sensitivity.json",
        dict(**result, sources={path.as_posix(): digest(path) for path in paths}),
    )
    print(result["locked"], result["revised"], result["helped"])
    for k, s in result["calibration"]["scores"].items():
        print(k, s["nll"], s["brier"], s["ece"])
