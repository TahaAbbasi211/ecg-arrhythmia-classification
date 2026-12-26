"""Patient-grouped supervised contrastive training and replay of hard ECG examples."""

import argparse
import hashlib
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
from scripts.dro_report import read
from src.replay_metric import MODES, morphology, design, forward
from src.research import RUN, REPORT, save


class Encoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, 64)
        self.proj = nn.Linear(64, 24)
        self.head = nn.Linear(24, 3, bias=False)

    def forward(self, x):
        z = F.normalize(self.proj(F.dropout(self.fc(x).relu(), 0.12, self.training)))
        return z, 8 * z @ F.normalize(self.head.weight).T


def contrast(z, y, g, w, shape=True):
    """Only different patients can provide positives. V/F lookalikes get extra weight."""
    same = y[:, None] == y
    positive = same & (g[:, None] != g)
    use = positive | ~same
    logits = z @ z.T / 0.16
    weights = positive.float()
    if shape:
        cos = torch.minimum(w[:, 0] @ w[:, 0].T, w[:, 1] @ w[:, 1].T).clamp(0, 1)
        rival = (~same) & (y[:, None] > 0) & (y > 0)
        logits = logits + 2 * cos * rival
        weights = weights * (0.2 + cos**2)
    logp = logits - logits.masked_fill(~use, torch.finfo(logits.dtype).min).logsumexp(1, keepdim=True)
    return -(weights * logp).sum(1).div(weights.sum(1).clamp_min(1)).mean()


def sampling(y, g, balanced):
    """Equal class mass and, within each class, equal mass per contributing patient."""
    result = np.zeros(len(y))
    for label in range(3):
        select = y == label
        if not select.any():
            raise ValueError("Missing class")
        _, ix, n = np.unique(g[select], return_inverse=True, return_counts=True)
        result[select] = 1 / (n[ix] * len(n)) if balanced else 1 / select.sum()
    return result / 3


def hard_pool(loss, y, g, balanced):
    """Remember the highest loss quarter of each class-patient cell."""
    ids = np.lexsort((-loss, g, y))
    change = np.r_[True, (np.diff(g[ids]) != 0) | (np.diff(y[ids]) != 0)]
    offsets = np.flatnonzero(change)
    size = np.diff(np.r_[offsets, len(ids)])
    keep = ids[np.arange(len(ids)) - np.repeat(offsets, size) < np.repeat((size + 3) // 4, size)]
    return keep, sampling(y[keep], g[keep], balanced)


def fit(a, y, g, mode, seed, steps=200):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    w = torch.from_numpy(morphology(a))
    x = design(a, mode.startswith("blind"))
    mu = x.mean(0)
    sd = x.std(0).clip(min=0.02)
    x = torch.from_numpy(((x - mu) / sd).clip(-5, 5))
    target = torch.from_numpy(y)
    group = torch.from_numpy(g)
    net = Encoder(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    balanced = mode != "no_balance"
    proba = sampling(y, g, balanced)
    replayed = 0
    bank = None
    for step in range(steps):
        if step and step % 40 == 0 and mode not in ("no_replay", "ce_only"):
            net.eval()
            with torch.no_grad():
                logits = net(x)[1]
                difficulty = F.cross_entropy(logits, target, reduction="none").numpy()
            bank, weights = hard_pool(difficulty, y, g, balanced)
            net.train()
        ids = rng.choice(len(y), 128, p=proba)
        if bank is not None:
            ids[:32] = rng.choice(bank, 32, p=weights)
            replayed += 32
        z, logits = net(x[ids])
        b = target[ids]
        loss = F.cross_entropy(logits, b)
        if mode != "ce_only":
            loss = loss + 0.28 * contrast(z, b, group[ids], w[ids], mode != "no_shape")
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    state = dict(
        mean=mu,
        scale=sd,
        w1=net.fc.weight.detach().numpy(),
        b1=net.fc.bias.detach().numpy(),
        w2=net.proj.weight.detach().numpy(),
        b2=net.proj.bias.detach().numpy(),
        head=net.head.weight.detach().numpy(),
    )
    with torch.no_grad():
        z, logits = net(x[:512])
    zz, s = forward(design(a[:512], mode.startswith("blind")), state)
    np.testing.assert_allclose(z.numpy(), zz, atol=2e-6)
    np.testing.assert_allclose(logits.softmax(1).numpy(), s, atol=3e-6)
    return state, replayed


def train(mode, data):
    a, y, patients, f = [data[k] for k in ("a", "y", "patient", "fold")]
    y = np.where(y == 3, 2, np.where(y == 2, 1, 0)).astype(np.int64)
    keys, g = np.unique(patients, return_inverse=True)
    folds = read("ha-frozen")["folds"]
    if set(keys) != set(folds) or any(f[i] != folds[k] for i, k in enumerate(patients)):
        raise ValueError("Fold drift")
    seed = 73 if mode in ("replicate", "blind73") else 42
    oof = np.empty((len(y), 3))
    emb = np.empty((len(y), 24), np.float32)
    logs = []
    for part in (0, 1, 2, 3, None):
        test = f == part
        if set(g[test]) & set(g[~test]):
            raise ValueError("Patient leakage")
        state, n = fit(a[~test], y[~test], g[~test], mode, seed)
        logs.append(
            dict(
                fold=part,
                patients=len(np.unique(g[~test])),
                heldout=keys[np.unique(g[test])],
                replayed=n,
            )
        )
        if part is None:
            break
        emb[test], oof[test] = forward(design(a[test], mode.startswith("blind")), state)
        print(mode, part, flush=True)
    fv = y != 0
    ap = average_precision_score(y[fv] == 2, oof[fv, 2] / oof[fv, 1:].sum(1))
    print(mode, "F vs V AP", ap, flush=True)
    path = REPORT / f"mr-{mode}.npz"
    np.savez_compressed(path, **state)
    np.savez(RUN / f"mr-{mode}-oof.npz", z=emb, prob=oof)
    save(
        RUN / f"mr-{mode}.json",
        dict(seed=seed, ap=ap, folds=logs, sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="+", choices=MODES)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        with np.load(RUN / "ha-cache.npz") as file:
            data = dict(file)
        for name in parser.parse_args().modes:
            train(name, data)
