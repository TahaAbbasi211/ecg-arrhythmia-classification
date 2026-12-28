"""Train patient-balanced contrastive models using only the two development groups."""

from functools import lru_cache
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.pv_cache import cache_file
from scripts.pr_freeze import partition, unit
from scripts.qv_temporal import RHYTHM, REPLICATION
from scripts.svc_cache import path
from scripts.verify_assets import digest
from src.research import REPORT, save
from src.sv_clusters import FIELDS
from src.sv_boundary import evidence, logits, margin, select

SEEDS = (13, 43, 83)
CAP = 6


@lru_cache(None)
def groups():
    g = read("pr-frozen")["protocol"]["groups"]
    for name in (RHYTHM.name, REPLICATION.name):
        for k in read("pr-frozen")["protocol"]["ids"]:
            g[partition(name, k)].setdefault(name, []).append(k)
    return g


def protocol():
    inputs = [
        REPORT / "pr-frozen.json",
        REPORT / "pr-summary.json",
        Path("src/sv_clusters.py"),
        Path("src/sv_boundary.py"),
        Path("scripts/svc_cache.py"),
        Path("scripts/svc_train.py"),
    ]
    return dict(
        inputs={p.as_posix(): digest(p) for p in inputs},
        groups=groups(),
        seeds=list(SEEDS),
        fields=list(FIELDS),
        cap=CAP,
        primary="svdb",
        target="V to S on retained calls only",
        safeguard="No wrong changes or lost V in either development group",
        evaluation="Held-out patients for this layer. Compare class metrics at 36 and 54 samples.",
    )


def collect(cohort):
    rows = []
    for db, keys in cohort.items():
        for key in keys:
            with np.load(path(db, key)) as a, np.load(cache_file(db, key)) as r:
                np.testing.assert_array_equal(a["p"], r["p"])
                x = a["x"]
                if x.shape[1] != len(FIELDS):
                    raise ValueError("Stale features")
                y = r["y"][a["idx"]]
                rows.append((x, y, np.repeat(unit(db, key), len(x)), np.repeat(db + "-" + key, len(x))))
    return [np.concatenate(p) for p in zip(*rows, strict=True)]


def weights(y, people):
    # First balance subjects within each truth stratum. Then balance S, V and other calls.
    w = np.zeros(len(y))
    for label, mass in ((1, 0.5), (2, 0.3), (0, 0.2)):
        mask = y == label if label else ~np.isin(y, [1, 2])
        ids, inverse, count = np.unique(people[mask], return_inverse=True, return_counts=True)
        if not len(ids):
            raise ValueError("Missing training stratum")
        w[mask] = mass / len(ids) / count[inverse]
    return w


def loss(embedding, labels, patients):
    """Mine the closest wrong class for every S and a positive from a different patient."""
    import torch

    similarity = embedding @ embedding.T
    valid = labels[:, None] & labels[None, :] & (patients[:, None] != patients[None, :])
    anchors = valid.any(1)
    if not anchors.any() or labels.all():
        return embedding.sum() * 0
    # Mean positive similarity is stable when several subjects have only one S.
    pos = (similarity * valid).sum(1) / valid.sum(1).clamp(min=1)
    neg = similarity.masked_fill(labels[None, :], -2.0).max(1).values
    return torch.relu(0.30 + neg[anchors] - pos[anchors]).mean()


def train(data, seed, contrast=True):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y, u, _ = data
    ix = np.unique(u, return_inverse=True)[1]
    w = weights(y, u)
    center = w @ x
    scale = np.maximum(np.sqrt(w @ ((x - center) ** 2)), 0.025)
    a = torch.tensor(np.clip((x - center) / scale, -5.0, 5.0), dtype=torch.float32)
    b = torch.tensor(y == 1)
    patient = torch.tensor(ix)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 12), nn.Tanh())
    axis = nn.Parameter(torch.randn(12))
    opt = torch.optim.AdamW([*net.parameters(), axis], lr=0.003, weight_decay=0.01)
    for step in range(400):
        batch = rng.choice(len(a), size=160, p=w)
        h = F.normalize(net(a[batch]), dim=1)
        logit = h @ F.normalize(axis, dim=0)
        objective = F.binary_cross_entropy_with_logits(5 * logit, b[batch].float())
        if contrast:
            objective = objective + 0.6 * loss(h, b[batch], patient[batch])
        opt.zero_grad()
        objective.backward()
        opt.step()
    with torch.no_grad():
        state = dict(
            center=center,
            scale=scale,
            layers=[
                dict(weight=layer.weight.numpy(), bias=layer.bias.numpy()) for layer in (net[0], net[2])
            ],
            axis=F.normalize(axis, dim=0).numpy(),
        )
        expected = F.normalize(net(a), dim=1) @ F.normalize(axis, dim=0)
        np.testing.assert_allclose(logits(x, state), expected.numpy(), atol=2e-5)
    return state


def threshold(scored, data):
    # Rank by the most confident error of any subject, never by pooled accuracy.
    _, y, u, _ = data
    bad = (y != 1) & np.isfinite(scored)
    maxima = [float(scored[bad & (u == k)].max()) for k in np.unique(u[bad])]
    return max(maxima, default=-1.0)


def select_policy(models, sets):
    scores = [margin(d[0], evidence(d[0], models)) for d in sets]
    worst = [threshold(s, d) for s, d in zip(scores, sets, strict=True)]
    limit = max(0.32, max(worst) + 0.035)
    fixed_limit = max(
        0.32, max(threshold(margin(d[0], evidence(d[0], models), False), d) for d in sets) + 0.035
    )
    summary = []
    for (x, y, u, rec), s in zip(sets, scores, strict=True):
        chosen = np.zeros(len(x), bool)
        for k in np.unique(rec):
            ids = np.flatnonzero(rec == k)
            chosen[ids[select(s[ids], limit, CAP)]] = True
        if np.any(y[chosen] != 1):
            raise ValueError("Invalid training threshold")
        summary.append(
            dict(
                samples=len(x),
                truth=np.bincount(y, minlength=6),
                correct=int(chosen.sum()),
                people=len(np.unique(u[chosen])),
                svdb=int(np.sum(chosen & np.char.startswith(u, "svdb-"))),
            )
        )
    return dict(
        models=models, limit=limit, fixed_limit=fixed_limit, cap=CAP, worst=worst, development=summary
    )


def main():
    cfg = protocol()
    sets = [collect(groups()[g]) for g in ("fit", "calibrate")]
    policies = {}
    for name in ("contrast", "plain"):
        models = [train(sets[0], seed, name == "contrast") for seed in SEEDS]
        policy = select_policy(models, sets)
        print(name, policy["limit"], policy["worst"], policy["development"], flush=True)
        policies[name] = policy
    save(REPORT / "svc-frozen.json", dict(protocol=cfg, **policies))


if __name__ == "__main__":
    main()
