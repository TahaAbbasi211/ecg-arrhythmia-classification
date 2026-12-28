"""Train two relational message passing layers and matched ablations."""

import numpy as np
from scripts.tg_cache import cache, split
from scripts.pv_cache import cache_file
from scripts.pt_report import subject
from scripts.dro_report import read
from scripts.svc_train import weights
from src.graph_scores import design, logits, margin
from src.research import RUN

SEEDS = (13, 43, 83)
MODES = ("graph", "temporal", "node")


def collect(group):
    rows = []
    links = read("svc-summary")["links"]
    for d, k in split()[group]:
        with np.load(cache(d, k)) as a, np.load(cache_file(d, k)) as r:
            np.testing.assert_array_equal(a["p"], r["p"])
            idx = a["idx"]
            if len(idx):
                y = r["y"][idx]
                rows.append((a["x"], y, np.repeat(subject(d, k, links), len(idx)), idx))
    return [np.concatenate(v) for v in zip(*rows, strict=True)]


def train(data, mode, seed):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x, y, u, _ = data
    w = weights(y, u)
    h = design(x, mode)
    ref = h[rng.choice(len(h), 2048, p=w)].reshape(-1, h.shape[-1]).astype(float)
    center = ref.mean(0)
    scale = np.maximum(0.025, ref.std(0))
    z = torch.from_numpy(np.clip((h - center.astype("f")) / scale.astype("f"), -4, 4))
    target = torch.tensor(np.where(y > 2, 0, y), dtype=torch.long)
    m = h.shape[1]
    layers = nn.ModuleList([nn.Linear(m * h.shape[-1], 20), nn.Linear(m * 20, 12), nn.Linear(12, 3)])
    opt = torch.optim.AdamW(layers.parameters(), lr=0.002, weight_decay=0.025)

    def forward(h):
        local = torch.tanh(layers[0](h.flatten(-2)))
        root = torch.tanh(layers[1](local.flatten(-2)))
        return layers[2](root)

    for _ in range(500):
        pick = rng.choice(len(z), 192, p=w)
        loss = nn.functional.cross_entropy(forward(z[pick]), target[pick])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        state = dict(
            mode=mode,
            seed=seed,
            center=center,
            scale=scale,
            layers=[dict(w=layer.weight.numpy(), b=layer.bias.numpy()) for layer in layers],
        )
        np.testing.assert_allclose(logits(x[:512], state), forward(z[:512]).numpy(), atol=2e-5)
    return state


if __name__ == "__main__":
    import json
    from src.research import save

    data = {name: collect(name) for name in ("fit", "calibrate", "target")}
    for name, (x, y, u, idx) in data.items():
        print(name, len(y), np.bincount(y), len(np.unique(u)), flush=True)
    for mode in MODES:
        models = [train(data["fit"], mode, seed) for seed in SEEDS]
        dest = RUN / f"tg-{mode}.json"
        save(dest, models)
        models = json.loads(dest.read_text())
        for name, (x, y, u, idx) in data.items():
            z = margin(x, models)
            np.savez(RUN / f"tg-{mode}-{name}.npz", score=z, x=x[:, 0, 0], y=y, u=u, idx=idx)
            print(mode, name, np.round([np.max(z[y != 1]), np.max(z[y == 1])], 2), flush=True)
