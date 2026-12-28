"""Train only on historical fitting patients. Score calibration patients separately."""

import json
import numpy as np
from scripts.encoder_cache import cache as previous
from scripts.encoder_lopo import groups
from scripts.mst_cache import cache
from scripts.pv_cache import cache_file
from scripts.svc_train import weights
from scripts.tg_cache import split
from src.encoder_features import COLUMNS
from src.research import RUN, save

SEEDS = (31, 61, 97)


def collect(group):
    ids = {r: u for u, items in groups().items() for r in items}
    rows = []
    for d, k in split()[group]:
        with np.load(previous(d, k)) as a:
            idx = a["idx"]
            if not len(idx):
                continue
            with np.load(cache(d, k)) as c, np.load(cache_file(d, k)) as r:
                np.testing.assert_array_equal(a["p"], r["p"])
                np.testing.assert_array_equal(c["centers"], a["p"][idx])
                rows.append((c["w"], a["x"], r["y"][idx], np.repeat(ids[d, k], len(idx))))
    return [np.concatenate(v) for v in zip(*rows, strict=True)]


def train(data, center, scale, seed, mode):
    import torch
    from torch.nn import functional as F
    from src.mst_model import Transformer, normalize, supervised_contrastive

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w, x, y, u = data
    prob = weights(y, u)
    wave = torch.from_numpy(w)
    features = torch.from_numpy(normalize(x, center, scale))
    target = torch.as_tensor(np.where(y > 2, 0, y), dtype=torch.long)
    people = torch.as_tensor(np.unique(u, return_inverse=True)[1], dtype=torch.long)
    model = Transformer(mode)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.025)
    for step in range(320):
        ids = rng.choice(len(y), 96, p=prob)
        signal = wave[ids]
        signal = signal + 0.025 * torch.randn_like(signal)
        output, h = model(signal, F.dropout(features[ids], p=0.1))
        loss = F.cross_entropy(output, target[ids], label_smoothing=0.02)
        if mode != "plain":
            loss = loss + 0.15 * supervised_contrastive(h, target[ids], people[ids])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return dict(seed=seed, mode=mode, params={k: v.numpy() for k, v in model.state_dict().items()})


if __name__ == "__main__":
    from src.mst_model import MODES, restore, predict

    fit = collect("fit")
    cal = collect("calibrate")
    if set(fit[3]) & set(cal[3]) or "svdb-852" in set(fit[3]) | set(cal[3]):
        raise ValueError("Patient leakage")
    for data in (fit, cal):
        print(len(set(data[3])), np.bincount(data[2]), flush=True)
    h = fit[1][:, : len(COLUMNS)]
    center = h.mean(0)
    scale = np.maximum(h.std(0), 0.025)
    for mode in MODES:
        family = []
        for seed in SEEDS:
            family.append(train(fit, center, scale, seed, mode))
            print(mode, seed, flush=True)
        path = RUN / f"mst-{mode}.json"
        save(path, dict(center=center, scale=scale, family=family))
        models = [restore(m) for m in json.loads(path.read_text())["family"]]
        for group, (w, x, y, u) in (("fit", fit), ("calibrate", cal)):
            logits = predict(w, x, models, center, scale)
            np.savez(RUN / f"mst-{mode}-{group}.npz", x=x, y=y, u=u, logits=logits)
