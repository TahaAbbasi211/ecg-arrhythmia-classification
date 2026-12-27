"""Learn from hard F labels and nested, patient-held-out teacher probabilities."""

from hashlib import sha256
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from scripts.dro_report import read
from src.research import REPORT, RUN, save
from src.residual_student import MODES, design, student, transform, predict


def fit(x, y, g, train, soft, mode):
    torch.manual_seed(42)
    net = student()
    mu = x[train].mean(0)
    sd = x[train].std(0).clamp_min(0.02)
    if not np.isfinite(soft[train]).all() or np.any(y[train] == 4):
        raise ValueError("Invalid training targets")
    truth = (y == 3).astype("f")
    target = truth if mode == "hard" else 0.55 * truth + 0.45 * soft
    rng = np.random.default_rng(42)
    batches = []
    for label, count in ((0, 80), (1, 8), (2, 20), (3, 16), (5, 4)):
        ids = train[y[train] == label]
        _, inv, n = np.unique(g[ids], return_inverse=True, return_counts=True)
        weights = 1 / np.sqrt(n[inv])
        batches.append(rng.choice(ids, (600, count), p=weights / weights.sum()))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.015)
    for step, ids in enumerate(np.column_stack(batches)):
        if step == 480:
            opt.param_groups[0]["lr"] = 0.0004
        logits = net(transform(x[ids], mu, sd, mode)).flatten()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, torch.from_numpy(target[ids])
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, mu, sd


def train():
    data = dict(np.load(RUN / "mt-development.npz"))
    g, f, y, segment, values = [data[k] for k in ("patients", "fold", "y", "segment", "values")]
    if np.any(np.diff(segment) < 0):
        raise ValueError("Interleaved records")
    x = torch.from_numpy(np.vstack([design(values[segment == i]) for i in np.unique(segment)]))
    with np.load(RUN / "p-development.npz") as p:
        np.testing.assert_array_equal(p["y"], y)
        np.testing.assert_array_equal(p["rec"], segment)
        np.testing.assert_array_equal(p["subjects"][segment], g)
        normal = p["scores"].argmax(1) == 0
    with np.load(RUN / "rs-teacher.npz") as t:
        outer, inner = t["outer"], t["inner"]
    folds = read("tcp-frozen")["folds"]
    np.testing.assert_array_equal(f, [folds[p] for p in g])
    out = dict(teacher=outer, normal=normal)
    checkpoints = {}
    for mode in MODES:
        oof = np.empty_like(outer)
        for part in (0, 1, 2, 3, None):
            test = f == part
            train = np.flatnonzero(~test & (y != 4))
            if set(g[test]) & set(g[train]):
                raise ValueError("Patient overlap")
            soft = outer if part is None else inner[part]
            net, mu, sd = fit(x, y, g, train, soft, mode)
            if part is not None:
                oof[test] = predict(net, x[test], mu, sd, mode)
            print(mode, part, len(train), flush=True)
        out[mode] = oof
        path = REPORT / f"rs-{mode}.npz"
        np.savez_compressed(
            path,
            mean=mu.numpy(),
            scale=sd.numpy(),
            **{k: v.numpy() for k, v in net.state_dict().items()},
        )
        checkpoints[mode] = sha256(path.read_bytes()).hexdigest()
    np.savez(RUN / "rs-oof.npz", **out)
    save(RUN / "rs-models.json", checkpoints)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        train()
