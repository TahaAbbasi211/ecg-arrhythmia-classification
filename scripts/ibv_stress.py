"""Audit dependence on a single prototype donor and on the long-pause gate."""

from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scripts.ibv_cache import dataset
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.ibv import evidence
from src.ibv_retrieval import descriptor, retrieve
from src.research import REPORT, save


def sources():
    files = [Path("scripts/ibv_stress.py"), REPORT / "ibv-frozen.json", REPORT / "ibv-bank.json"]
    return {f.as_posix(): digest(f) for f in files}


def deletion_margins(d, bank):
    # For each of the top four owners, deletion replaces it with the fifth.
    x = descriptor(d)
    ids = np.asarray(bank["patient"])
    owners = np.unique(ids)
    labels = np.asarray(bank["label"])
    archive = np.asarray(bank["x"])
    by_class = []
    for c in range(3):
        dist = np.full((len(x), len(owners)), np.inf)
        for j, k in enumerate(owners):
            examples = archive[(ids == k) & (labels == c)]
            if len(examples):
                dist[:, j] = cdist(x, examples).min(axis=1)
                dist[d["patient"] == k, j] = np.inf
        nearest = np.partition(dist, 4, axis=1)[:, :5]
        base = nearest[:, :4].mean(axis=1)
        if not np.isfinite(nearest).all():
            raise ValueError("Too few independent owners for deletion")
        by_class.append(base[:, None] + np.maximum(nearest[:, 4:5] - dist, 0) / 4)
    return owners, np.minimum(by_class[0], by_class[1]) - by_class[2]


def stress(d, bank, frozen):
    limits = np.asarray(frozen["limits"])
    gates, scores, _, _ = evidence(d)
    selected = (gates & (scores > limits)).any(axis=1)
    relaxed = dict(d, post=np.where(d["post"] > 0.90, np.maximum(d["post"], 0.951), d["post"]))
    # Keep the original pause ratio and alter only the absolute duration check.
    rg = evidence(relaxed)[0]
    rg[:, 0] &= d["post"] > 1.6 * d["pre"]
    additional = (rg & (scores > limits)).any(axis=1) & ~selected
    use = gates.any(axis=1)
    q = {k: v[use] for k, v in d.items()}
    owners, margins = deletion_margins(q, bank)
    trials = []
    for m in margins.T:
        edited = evidence(dict(q, margin=m))[1]
        trials.append((gates[use] & (edited > limits)).any(axis=1))
    hits = np.sum(trials, axis=0)
    return dict(
        sources=sources(),
        donors=len(owners),
        shorter_pause_extra={t: np.bincount(d[t][additional], minlength=6) for t in ("ref36", "ref54")},
        records=[
            dict(patient=k, peak=int(p), ref36=int(lo), ref54=int(hi), changed=bool(old), hits=int(n))
            for k, p, lo, hi, old, n in zip(
                q["patient"], q["peaks"], q["ref36"], q["ref54"], selected[use], hits, strict=True
            )
        ],
    )


if __name__ == "__main__":
    d = dataset()
    d = {k: v[~d["donor"]] for k, v in d.items()}
    bank = read("ibv-bank")
    d.update(retrieve(d, d["patient"], bank))
    save(REPORT / "ibv-stress.json", stress(d, bank, read("ibv-frozen")))
