"""Patient-stratified ECG training with class-conditional Group DRO and F morphology prototypes."""

import numpy as np
from sklearn.cluster import KMeans
import torch
from torch import nn
from torch.nn import functional as F

MASS = np.array([0.56, 0.04, 0.16, 0.20, 0.04])
WIDTH = 278


def groups(labels, patients):
    if labels.ndim != 1 or patients.shape != labels.shape or set(np.unique(labels)) != set(range(5)):
        raise ValueError("Need five classes and aligned patients")
    ids = np.unique(patients, return_inverse=True)[1]
    row, group, n = np.unique(
        np.column_stack([labels, ids]), axis=0, return_inverse=True, return_counts=True
    )
    by_class = np.bincount(row[:, 0])
    # Blend equal patient mass with square-root frequency to limit singleton influence.
    mass = np.sqrt(n)
    mass /= np.bincount(row[:, 0], weights=mass)[row[:, 0]]
    base = 0.5 * mass + 0.5 / by_class[row[:, 0]]
    return group, row[:, 0], base, n


def adversary(base, classes, logits):
    """Exponentiated updates within class, mixed with the starting distribution."""
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite group risk")
    weights = base * np.exp(logits.clip(-30, 30))
    weights /= np.bincount(classes, weights=weights)[classes]
    return MASS[classes] * (0.5 * base + 0.5 * weights)


def prototypes(x, labels, patient_weight):
    positive = labels == 3
    shape = x[positive, 150:]
    if len(shape) < 8:
        raise ValueError("Insufficient F windows")
    fit = KMeans(n_clusters=8, n_init=8, random_state=42).fit(
        shape, sample_weight=patient_weight[positive].astype(np.float32)
    )
    return torch.as_tensor(fit.cluster_centers_), fit.labels_


def design(x, centers):
    if x.ndim != 2 or x.shape[1] != WIDTH or not np.isfinite(x).all():
        raise ValueError("Invalid features")
    t = torch.as_tensor(x, dtype=torch.float32)
    if centers is None:
        return t
    distance = torch.cdist(t[:, 150:], centers)
    return torch.cat([t, distance], 1)


def model(width):
    return nn.Sequential(
        nn.Linear(width, 96),
        nn.LayerNorm(96),
        nn.GELU(),
        nn.Dropout(0.18),
        nn.Linear(96, 48),
        nn.LayerNorm(48),
        nn.GELU(),
        nn.Linear(48, 5),
    )


def restore(state):
    net = model(len(state["mean"]))
    net.load_state_dict(state["model"])
    return net.eval()


@torch.inference_mode()
def predict(net, state, x):
    if not len(x):
        return np.empty(0, np.float32)
    t = design(x, state["centers"])
    v = ((t - state["mean"]) / state["std"]).clamp(-6, 6)
    return torch.cat([net(part).softmax(1)[:, 3] for part in v.split(2048)]).numpy()


def train(x, y, patients, seed=42, dro=True, cluster=True, epochs=12):
    if len(x) != len(y) or not np.isin(y, [0, 1, 2, 3, 5]).all():
        raise ValueError("Unexpected labels")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    labels = np.where(y == 5, 4, y)
    g, classes, base, n = groups(labels, patients)
    within = 1.0 / n[g]
    centers = None
    sizes = []
    if cluster:
        centers, assign = prototypes(x, labels, within)
        sizes = np.bincount(assign, minlength=8).tolist()
        # Split each patient's F mass equally across their observed morphologies.
        f = labels == 3
        pairs, inv, count = np.unique(
            np.column_stack([g[f], assign]), axis=0, return_inverse=True, return_counts=True
        )
        within[f] = 1.0 / (count[inv] * np.bincount(pairs[:, 0])[g[f]])
    t = design(x, centers)
    mean = t.mean(0)
    std = t.std(0, unbiased=False).clamp(min=1e-4)
    t = ((t - mean) / std).clamp(-6, 6)
    target = torch.as_tensor(labels, dtype=torch.long)
    net = model(t.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    logits = np.zeros_like(base)
    history = []
    for epoch in range(epochs):
        mass = adversary(base, classes, logits)
        sample = mass[g] * within
        ids = rng.choice(len(y), 6144, replace=True, p=sample / sample.sum())
        errors = []
        net.train()
        for chunk in np.split(ids, 48):
            inp = t[chunk] + 0.025 * torch.randn_like(t[chunk])
            loss = F.cross_entropy(net(inp), target[chunk], reduction="none")
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            errors.append(loss.detach().numpy())
        err = np.concatenate(errors)
        seen = np.bincount(g[ids], minlength=len(base))
        total = np.bincount(g[ids], weights=err, minlength=len(base))
        average = np.bincount(labels[ids], weights=err, minlength=5) / np.maximum(
            1, np.bincount(labels[ids], minlength=5)
        )
        # Shrink noisy risk estimates before updating the per-class adversary.
        risk = (total + 4 * average[classes]) / (seen + 4)
        if dro:
            logits += 0.32 * (risk - average[classes]).clip(-1, 1)
        history.append(
            dict(
                loss=float(err.mean()),
                worst=float(risk.max()),
                largest_F_share=float(mass[classes == 3].max() / MASS[3]),
            )
        )
    return dict(
        model=net.state_dict(),
        centers=centers,
        mean=mean,
        std=std,
        seed=seed,
        history=history,
        sizes=sizes,
    )
