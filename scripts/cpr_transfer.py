"""Separate retrospective patient-held-out adaptation on SVDB and LTSTDB."""

from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scripts.cpr_cache import cache, cohorts, links, patient
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.cpr import evidence, probability, MODES
from src.encoder_features import COLUMNS
from src.mst_policy import patient_weights
from src.research import REPORT, save

HEADS = ("incoming", *MODES)
K = (1, 5, 10)


def blend(values, y, u):
    """Shrink the convex score mixture toward the incoming Transformer."""
    w = patient_weights(u)
    initial = np.zeros(values.shape[1])
    initial[0] = 1

    def objective(b):
        return w @ np.square(values @ b - (y == 1)) + 0.005 * np.square(b - initial).sum()

    fit = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0, 1)] * len(initial),
        constraints=dict(type="eq", fun=lambda b: b.sum() - 1),
        tol=1e-10,
    )
    if not fit.success:
        raise ValueError("Invalid transfer weights")
    return fit.x / fit.x.sum()


def scores(cfg, items, domain):
    mapping = links()
    rows = []
    for d, k in items:
        with np.load(cache(d, k)) as a:
            idx = a["idx"]
            if not len(idx):
                continue
            x, p = a["x"], a["prob"]
            u = np.repeat(patient(d, k, mapping), len(idx))
            h = evidence(x, p, u, cfg["bank"])
            values = np.column_stack([p] + [probability(h, m, cfg["heads"][m], domain) for m in MODES])
            f = dict(zip(COLUMNS, x.T))
            local = (
                (f["s_ssl_nearest"] < 0.25)
                & (f["s_timing"] < 0.12)
                & (f["v_rate"] < 0.15)
                & (f["cluster_v"] < 0.1)
                & (p > 0.3)
            )
            rows.append((values, a["y"][idx], u, local))
    return [np.concatenate(v) for v in zip(*rows, strict=True)]


def fold(values, y, u, local, person):
    test = u == person
    train = ~test
    if not test.any() or not train.any():
        raise ValueError("Invalid outer patient")
    weights = blend(values[train], y[train], u[train])
    q = values @ weights
    negatives = train & local & (y != 1)
    limit = max(0.5, q[negatives].max() + 0.05) if negatives.sum() >= 5 else 1.0
    calls = local[test] & (q[test] > limit)
    stats = {}
    for key, v in zip((*HEADS, "adaptive"), [*values.T, q], strict=True):
        prob = v[test]
        target = y[test] == 1
        order = np.argsort(-prob, kind="stable")
        loss = -np.log(np.clip(np.where(target, prob, 1 - prob), 1e-15, 1))
        stats[key] = dict(
            nll=float(loss.mean()),
            brier=float(np.square(prob - target).mean()),
            hits=[int(target[order[:k]].sum()) for k in K],
        )
    return dict(
        train=sorted(set(u[train].tolist())),
        weights=weights,
        limit=limit,
        candidates=int(test.sum()),
        positive=int((y[test] == 1).sum()),
        moves=np.bincount(y[test][calls], minlength=6),
        scores=stats,
    )


def summarize(folds):
    entries = list(folds.values())
    result = {}
    for key in (*HEADS, "adaptive"):
        a = [r["scores"][key] for r in entries]
        result[key] = dict(
            nll=float(np.mean([r["nll"] for r in a])),
            brier=float(np.mean([r["brier"] for r in a])),
            hits=np.sum([r["hits"] for r in a], 0),
            helped=np.sum([np.array(r["hits"]) > 0 for r in a], 0),
        )
    return dict(
        scores=result,
        moves=np.sum([r["moves"] for r in entries], 0),
        reviews=[sum(min(k, r["candidates"]) for r in entries) for k in K],
    )


def run():
    cfg = read("cpr-frozen")
    groups = cohorts()
    items = dict(
        svdb=[r for r in groups["test"] if r[0] == "svdb"],
        ltstdb=sum([v for g, v in groups.items() if g.startswith("ltstdb")], []),
    )
    excluded = set().union(*(cfg["protocol"]["groups"][k] for k in ("fit", "calibrate", "target")))
    out = {}
    for d, rows in items.items():
        data = scores(cfg, rows, d)
        if set(data[2]) & excluded:
            raise ValueError("Source overlap")
        folds = {str(person): fold(*data, person) for person in np.unique(data[2])}
        out[d] = dict(folds=folds, summary=summarize(folds))
    return out


if __name__ == "__main__":
    paths = [Path("scripts/cpr_transfer.py"), REPORT / "cpr-frozen.json", REPORT / "cpr-summary.json"]
    results = run()
    save(
        REPORT / "cpr-transfer.json",
        dict(groups=results, budgets=list(K), sources={p.as_posix(): digest(p) for p in paths}),
    )
    for d, r in results.items():
        print(d, r["summary"])
