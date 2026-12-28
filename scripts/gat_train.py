"""Fit patient-balanced temporal graph attention on the original weight fitting IDs."""

import json
from functools import lru_cache
import numpy as np
from scripts.dro_report import read
from scripts.pv_cache import cache_file
from scripts.svc_train import weights
from scripts.tg_cache import cache, split
from scripts.pt_report import subject
from src.graph_guard import guarded
from src.graph_scores import scores
from src.percentile_gat import augment, logits, evidence
from src.research import RUN, save

SEEDS = (13, 43, 83, 103, 127)


@lru_cache(None)
def parent():
    return read("tg-frozen")


def inputs(d, k):
    with np.load(cache(d, k)) as a, np.load(cache_file(d, k)) as r:
        np.testing.assert_array_equal(a["p"], r["p"])
        p, prior, keep, idx, x = [a[key] for key in ("p", "prior", "keep", "idx", "x")]
        cfg = parent()
        old = scores(x, cfg["models"])
        b = guarded(prior, keep, idx, x, old, cfg["limits"])
        select = b[idx] == 2
        h = augment(p, r["base"], keep, x)
        return b, keep, idx[select], h[select], old["full"][select]


def collect(group):
    rows = []
    links = read("svc-summary")["links"]
    for d, k in split()[group]:
        _, _, idx, h, prev = inputs(d, k)
        if len(idx):
            with np.load(cache_file(d, k)) as a:
                rows.append((h, a["y"][idx], np.repeat(subject(d, k, links), len(idx)), idx, prev))
    return [np.concatenate(v) for v in zip(*rows, strict=True)]


def train(data, seed, regularized=False):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x, y, u, _, _ = data
    w = weights(y, u)
    ref = x[rng.choice(len(x), 2048, p=w)].reshape(-1, x.shape[-1]).astype(float)
    center = ref.mean(0)
    scale = np.maximum(0.025, ref.std(0))
    z = torch.from_numpy(np.clip((x - center.astype("f")) / scale.astype("f"), -4, 4))
    target = torch.tensor(np.where(y > 2, 0, y), dtype=torch.long)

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
    for _ in range(360 if regularized else 500):
        pick = rng.choice(len(z), 160, p=w)
        h = z[pick]
        if regularized:
            mask = nn.functional.dropout(torch.ones(len(h), 1, 1, h.shape[-1]), p=0.20)
            h = h * mask
        loss = nn.functional.cross_entropy(
            net(h), target[pick], label_smoothing=0.03 if regularized else 0.0
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        state = dict(
            seed=seed,
            regularized=regularized,
            center=center,
            scale=scale,
            layers=[layer.export() for layer in net[:2]],
            weight=net[2].weight.numpy(),
            bias=net[2].bias.numpy(),
        )
        np.testing.assert_allclose(logits(x[:256], state), net(z[:256]).numpy(), atol=2e-5)
    return state


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regularized", action="store_true")
    args = parser.parse_args()
    tag = "gat-reg" if args.regularized else "gat"
    data = collect("fit")
    print("fit", len(data[1]), np.bincount(data[1]), flush=True)
    models = []
    for seed in SEEDS:
        models.append(train(data, seed, args.regularized))
        print("trained", seed, flush=True)
    save(RUN / f"{tag}-models.json", models)
    models = json.loads((RUN / f"{tag}-models.json").read_text())
    for name in ("target", "fit", "calibrate"):
        x, y, u, idx, prev = data if name == "fit" else collect(name)
        mean, std, low = evidence(x, models)
        np.savez(
            RUN / f"{tag}-{name}.npz",
            x=x[:, 0, 0],
            y=y,
            u=u,
            idx=idx,
            prev=prev,
            mean=mean,
            std=std,
            low=low,
        )
        print(name, len(y), np.bincount(y), flush=True)
