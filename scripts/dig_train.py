"""Fit a patient-balanced graph with conditional domain alignment and consistency."""

import json
import numpy as np
from scripts.dig_cache import cache
from scripts.dro_report import read
from scripts.pt_report import subject
from scripts.pv_cache import cache_file
from scripts.svc_train import weights
from scripts.tg_cache import split
from src.domain_graph import COLUMNS, attach, logits, scores
from src.research import RUN, save

SEEDS = (17, 47, 89)
MODES = ("full", "plain", "graph", "aligned")


def collect(items):
    links = read("svc-summary")["links"]
    rows = []
    for d, k in items:
        with np.load(cache(d, k)) as a:
            idx = a["idx"]
            if not len(idx):
                continue
            x = attach(a["x"], a["proto"])
            with np.load(cache_file(d, k)) as r:
                np.testing.assert_array_equal(a["p"], r["p"])
                y = r["y"][idx]
        domain = "ltafdb" if d.startswith(("af", "ltafdb")) else d
        rows.append((x, y, np.repeat(subject(d, k, links), len(idx)), np.repeat(domain, len(idx)), idx))
    return [np.concatenate(v) for v in zip(*rows, strict=True)]


def partners(labels, domains, prob):
    # Draw a second graph of the same true class from a different source.
    pools = {}
    for c, d in set(zip(labels.tolist(), domains.tolist(), strict=True)):
        ids = np.flatnonzero((labels == c) & (domains != d))
        if len(ids):
            pools[c, d] = (ids, prob[ids] / prob[ids].sum())
    return pools


def train(data, seed, mode):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x, y, u, domains, _ = data
    w = weights(y, u)
    ref = x[rng.choice(len(x), 2048, p=w)].reshape(-1, x.shape[-1]).astype(float)
    center = ref.mean(0)
    scale = np.maximum(0.025, ref.std(0))
    z = torch.from_numpy(np.clip((x - center.astype("f")) / scale.astype("f"), -4, 4))
    if mode == "graph":
        z[..., len(COLUMNS) :] = 0
    labels = np.where(y > 2, 0, y)
    target = torch.tensor(labels, dtype=torch.long)
    pools = partners(labels, domains, w)

    class Layer(nn.Module):
        def __init__(self, width, out):
            super().__init__()
            self.q = nn.Linear(width, out, bias=False)
            self.k = nn.Linear(width, out, bias=False)
            self.relation = nn.Parameter(torch.randn(5, out) * 0.1)
            self.axis = nn.Parameter(torch.randn(out) * 0.25)
            self.bias = nn.Parameter(torch.zeros(out))

        def forward(self, h):
            q = self.q(h[..., 0:1, :])
            k = self.k(h) + self.relation
            a = torch.softmax(torch.tanh(q + k) @ self.axis, dim=-1)
            return torch.tanh(q[..., 0, :] + (a[..., None] * k).sum(-2) + self.bias)

        def export(self):
            return dict(
                q=self.q.weight.numpy(),
                k=self.k.weight.numpy(),
                relation=self.relation.numpy(),
                axis=self.axis.numpy(),
                bias=self.bias.numpy(),
            )

    net = nn.Sequential(Layer(x.shape[-1], 20), Layer(20, 12), nn.Linear(12, 3))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.025)
    for _ in range(400):
        pick = rng.choice(len(z), 112, p=w)
        left, right = [], []
        for (c, d), (ids, prob) in sorted(pools.items()):
            selected = np.flatnonzero((labels[pick] == c) & (domains[pick] == d))
            left.extend(selected)
            right.extend(rng.choice(ids, len(selected), p=prob))
        pair = np.array(left, dtype=int)
        both = np.r_[pick, np.array(right, dtype=int)]
        h = z[both]
        mask = nn.functional.dropout(torch.ones(len(h), 1, 1, h.shape[-1]), p=0.12)
        embedding = net[:2](h * mask)
        output = net[2](embedding)
        loss = nn.functional.cross_entropy(output, target[both], label_smoothing=0.02)
        if mode != "plain" and len(pair):
            other = embedding[len(pick) :]
            # Class-conditional mean alignment of paired source embeddings.
            parts = []
            for c in range(3):
                use = labels[pick[pair]] == c
                if use.any():
                    # Keep each source separate to prevent opposite shifts cancelling.
                    for d in np.unique(domains[pick[pair[use]]]):
                        subset = use & (domains[pick[pair]] == d)
                        delta = (embedding[pair[subset]] - other[subset]).mean(0)
                        parts.append(delta.square().mean())
            loss = loss + 0.6 * torch.stack(parts).mean()
            if mode != "aligned":
                a, b = output[pair].softmax(1), output[len(pick) :].softmax(1)
                loss = loss + 0.8 * (a - b).square().sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        state = dict(
            seed=seed,
            mode=mode,
            center=center,
            scale=scale,
            layers=[layer.export() for layer in net[:2]],
            weight=net[2].weight.numpy(),
            bias=net[2].bias.numpy(),
        )
        np.testing.assert_allclose(logits(x[:256], state), net(z[:256]).numpy(), atol=2e-5)
    return state


if __name__ == "__main__":
    data = collect(split()["fit"])
    print(len(data[1]), np.bincount(data[1]), np.unique(data[3], return_counts=True), flush=True)
    for mode in MODES:
        family = []
        for seed in SEEDS:
            family.append(train(data, seed, mode))
            print(mode, seed, flush=True)
        path = RUN / f"dig-{mode}.json"
        save(path, family)
        family = json.loads(path.read_text())
        for name in ("target", "fit", "calibrate"):
            x, y, u, _, idx = data if name == "fit" else collect(split()[name])
            np.savez(
                RUN / f"dig-{mode}-{name}.npz", x=x[:, 0, 0], y=y, u=u, idx=idx, stats=scores(x, family)
            )
