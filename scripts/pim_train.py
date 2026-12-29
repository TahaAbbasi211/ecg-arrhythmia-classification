"""Fit patient-class Group DRO and a conditional patient alignment penalty."""

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from scripts.arr_cache import split
from scripts.mvr_train import dataset, metrics
from src.pim import INPUTS, features, encode
from src.research import REPORT, save


def targets(y):
    return np.where(np.isin(y, [1, 2]), y, 0).astype(np.int64)


def group_weights(loss, prior, classes, log_ratio):
    """Exponentiated ascent on group risks within each class, with bounded tilt."""
    q = np.zeros_like(prior)
    for j, mass in enumerate((0.6, 0.2, 0.2)):
        ix = classes == j
        risk = loss[ix]
        update = risk - np.average(risk, weights=prior[ix])
        log_ratio[ix] = np.clip(log_ratio[ix] + 0.1 * update, -1.4, 1.4)
        w = prior[ix] * np.exp(log_ratio[ix])
        q[ix] = mass * w / w.sum()
    return q


def fit_encoder(train, cal, *, dro=True, alignment=True):
    import torch
    from torch import nn

    torch.manual_seed(42)
    torch.set_num_threads(1)
    x, y, u = train
    z, h, v = cal
    if set(u) & set(v):
        raise ValueError("Shared training and calibration patients")
    y = targets(y)
    a = features(x)
    center = np.median(a, axis=0)
    scale = np.maximum(np.std(np.clip(a, *np.percentile(a, [1, 99], axis=0)), axis=0), 0.03)
    tensor = torch.as_tensor(np.clip((a - center) / scale, -5, 5), dtype=torch.float32)
    truth = torch.from_numpy(y)
    groups, ix, counts = np.unique(
        3 * np.unique(u, return_inverse=True)[1] + y, return_inverse=True, return_counts=True
    )
    classes = groups % 3
    prior = np.minimum(counts / 15, 1)
    log_ratio = np.zeros_like(prior)
    index = torch.from_numpy(ix)
    count = torch.Tensor(counts)
    encoder = nn.Sequential(nn.Linear(len(INPUTS), 40), nn.Tanh(), nn.Linear(40, 12), nn.Tanh())
    head = nn.Linear(12, 3)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=0.014)
    history = []
    for epoch in range(90):
        optimizer.zero_grad()
        code = encoder(tensor)
        err = nn.functional.cross_entropy(head(code), truth, reduction="none")
        risk = torch.zeros(len(groups)).index_add_(0, index, err) / count
        means = torch.zeros(len(groups), 12).index_add_(0, index, code) / count[:, None]
        # Align patient centers only within the same class.
        penalty = sum(
            means[(classes == j) & (counts >= 15)].var(0, unbiased=False).mean() for j in range(3)
        )
        loss = risk.detach().numpy() if dro else np.zeros_like(prior)
        q = group_weights(loss, prior, classes, log_ratio)
        objective = torch.Tensor(q) @ risk + (0.35 if alignment else 0.0) * penalty
        objective.backward()
        optimizer.step()
        if epoch in (0, 29, 59, 89):
            history.append(
                dict(
                    epoch=epoch + 1,
                    alignment=penalty.item(),
                    risk=risk.detach().mean().item(),
                    max_weight=[float(q[classes == j].max() / q[classes == j].sum()) for j in range(3)],
                )
            )

    def export(layer):
        return [layer.weight.detach().numpy(), layer.bias.detach().numpy()]

    cfg = dict(
        inputs=INPUTS,
        center=center,
        scale=scale,
        layers=[export(encoder[0]), export(encoder[2])],
        head=export(head),
        history=history,
        roles=split(),
        groups=np.bincount(classes),
        fit=len(y),
        calibration=len(h),
    )
    with torch.no_grad():
        codes = encoder(torch.Tensor(np.clip((features(z) - center) / scale, -5, 5)))
        logits = head(codes).numpy().astype(float)
    _, inv, ns = np.unique(v, return_inverse=True, return_counts=True)
    weights = 1 / np.maximum(ns[inv], 100)
    for j, c in enumerate("SV", 1):
        gap = logits[:, j] - np.logaddexp(logits[:, 0], logits[:, 3 - j])
        label = (h == j).astype(int)
        reg = LogisticRegression(max_iter=500).fit(
            gap[:, None], label, sample_weight=weights / weights.mean()
        )
        slope, offset = reg.coef_.item(), reg.intercept_.item()
        if slope <= 0:
            raise ValueError("Nonmonotone calibration")
        cfg[c] = dict(
            calibration=[slope, offset],
            raw=metrics(label, expit(gap)),
            scaled=metrics(label, expit(gap * slope + offset)),
        )
    code, prob = encode(z[::13], cfg)
    np.testing.assert_allclose(code, codes.numpy()[::13], atol=2e-6)
    for j, c in enumerate("SV", 1):
        np.testing.assert_allclose(prob[c], regression(logits[::13], j, cfg[c]), atol=3e-6)
    print(history, cfg["S"], cfg["V"], flush=True)
    return cfg


def regression(logits, j, model):
    a, b = model["calibration"]
    return expit((logits[:, j] - np.logaddexp(logits[:, 0], logits[:, 3 - j])) * a + b)


if __name__ == "__main__":
    save(REPORT / "pim-frozen.json", fit_encoder(dataset("train"), dataset("calibration")))
