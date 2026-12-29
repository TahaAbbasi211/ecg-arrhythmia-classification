"""Train a temporal contrastive encoder only on the multi-view development patients."""

from pathlib import Path
import numpy as np
from scripts.tcr_cache import cache, items, group, model
from scripts.verify_assets import digest
from src.research import REPORT, save
from src.tcr_context import DIM, sequence

SEED = 1604


def examples(people):
    rng = np.random.default_rng(SEED)
    rows = []
    for item in items():
        person = group(item)
        if person not in people:
            continue
        with np.load(cache(*item)) as f:
            p, keep, prior, idx, y = [f[k] for k in ("p", "keep", "prior", "idx", "y")]
        if keep.sum() < 3:
            continue
        seq = sequence(p, keep, prior)
        label = y[keep]
        # Include every remaining hard candidate and a bounded sample of other beats per class.
        extra = []
        for c in (0, 1, 2):
            pos = np.flatnonzero(label == c)
            extra.append(rng.choice(pos, min(len(pos), 100), replace=False))
        hard = np.searchsorted(np.flatnonzero(keep), idx)
        use = np.unique(np.concatenate([hard, *extra]))
        if len(use):
            rows.append(
                (
                    seq[use],
                    np.where(label[use] > 2, 0, label[use]),
                    np.repeat(person, len(use)),
                    np.isin(use, hard),
                )
            )
    return [np.concatenate(v) for v in zip(*rows, strict=True)]


def train(people):
    import torch
    from torch import nn
    import torch.nn.functional as F

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    x, y, u, hard = examples(people)
    print("sample", len(x), len(set(u)), np.bincount(y), flush=True)
    center = x.mean(0)
    scale = np.maximum(x.std(0), 0.15)
    data = torch.tensor(np.clip((x - center) / scale, -5, 5), dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.long)
    net = nn.Sequential(nn.Linear(DIM, 48), nn.Tanh(), nn.Linear(48, 16))
    head = nn.Linear(16, 3)
    optimizer = torch.optim.AdamW([*net.parameters(), *head.parameters()], lr=0.003)
    pools = []
    for c in range(3):
        pos = np.flatnonzero(y == c)
        _, ids, mass = np.unique(u[pos], return_inverse=True, return_counts=True)
        w = (1 + 3 * hard[pos]) / np.sqrt(mass[ids])
        pools.append((pos, w / w.sum()))
    losses = []
    for step in range(800):
        idx = np.concatenate([rng.choice(pos, 48, replace=True, p=w) for pos, w in pools])
        # Two jittered views. Other same-class positives must come from another patient.
        a = data[idx]
        jitter = 0.035 * torch.randn_like(a)
        pair = torch.cat((a + jitter, a - jitter))
        z = F.normalize(net(pair), dim=1)
        truth = labels[idx].repeat(2)
        same = truth[:, None] == truth[None, :]
        names = np.tile(u[idx], 2)
        cross = torch.tensor(names[:, None] != names[None, :])
        twins = torch.eye(len(pair), dtype=torch.bool).roll(len(idx), 1)
        positive = twins | (same & cross)
        logits = z @ z.T / 0.18
        # Same-patient, same-class non-twins are neither positives nor negatives.
        logp = logits - torch.logsumexp(
            logits.masked_fill(same & ~positive, -torch.inf), 1, keepdim=True
        )
        contrast = -(logp * positive).sum(1) / positive.sum(1)
        loss = contrast.mean() + F.cross_entropy(head(z), truth)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 99:
            losses.append(loss.item())

    def weights(layer):
        return dict(matrix=layer.weight.detach().numpy().T, bias=layer.bias.detach().numpy())

    return dict(
        seed=SEED,
        people=people,
        count=len(x),
        losses=losses,
        center=center,
        scale=scale,
        first=weights(net[0]),
        second=weights(net[2]),
        head=weights(head),
    )


if __name__ == "__main__":
    paths = [
        REPORT / "mve-frozen.json",
        REPORT / "mve-summary.json",
        Path("scripts/tcr_cache.py"),
        Path("scripts/tcr_encoder.py"),
        Path("src/tcr_context.py"),
    ]
    out = train(model()["protocol"]["fit"])
    save(
        REPORT / "tcr-encoder.json",
        dict(**out, sources={path.as_posix(): digest(path) for path in paths}),
    )
    print(out["losses"])
