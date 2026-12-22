"""Train only on DS1. Usage: python -m scripts.deep --family temporal --epochs 20"""

import argparse
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from src.grouped import folds
from src.research import CFG, RUN, REPORT, save
from src.metrics import metrics, matrix
from src.deep_learning import BeatNet, sequences, loss
from src.calibration import reliability


def train(args):
    torch.manual_seed(CFG["seed"])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    d = np.load(RUN / "dev.npz")
    y, g = d["y"], d["g"]
    tr, va = next(folds(y, g, CFG["folds"]))
    tr = tr[y[tr] < 3]
    b = torch.tensor(d["beats"], dtype=torch.float32)
    b = (b - b.mean(1, keepdim=True)) / b.std(1, keepdim=True).clamp_min(1e-6)
    rr = torch.tensor(d["rr"] / 360, dtype=torch.float32)
    targets = torch.as_tensor(y, dtype=torch.long)
    indices = sequences(g, 1 if args.family == "temporal" else 0)
    net = BeatNet(args.family).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=2)
    w = torch.tensor(len(tr) / (3 * np.bincount(y[tr])), dtype=torch.float32, device=device)
    name = args.family + "-" + args.loss + ("-aug" if args.augment else "")
    last = RUN / (name + "-last.pt")
    best = RUN / (name + "-best.pt")
    history = []
    score = -1
    stale = 0
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["scheduler"])
        history, score, stale = state["history"], state["best"], state["stale"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
    for epoch in range(len(history), args.epochs):
        net.train()
        total = 0.0
        for ids in torch.as_tensor(tr)[torch.randperm(len(tr))].split(args.batch):
            x = b[indices[ids]].to(device)
            if args.augment:
                x = x * (0.95 + 0.1 * torch.rand(len(x), 1, 1, device=device)) + 0.01 * torch.randn_like(
                    x
                )
            opt.zero_grad()
            cost = loss(net(x, rr[ids].to(device)), targets[ids].to(device), w, args.loss)
            cost.backward()
            opt.step()
            total += cost.item() * len(ids)
        net.eval()
        with torch.no_grad():
            p = torch.cat(
                [
                    net(b[indices[i]].to(device), rr[i].to(device)).softmax(1).cpu()
                    for i in torch.as_tensor(va).split(args.batch)
                ]
            ).numpy()
        m = metrics(matrix(y[va], p.argmax(1)))
        f = m["macro_f1"]
        history.append([epoch + 1, total / len(tr), f])
        sched.step(f)
        stale += 1
        if f > score:
            score, stale = f, 0
            torch.save(net.state_dict(), best)
            np.save(RUN / (name + ".npy"), p)
        torch.save(
            dict(
                model=net.state_dict(),
                opt=opt.state_dict(),
                scheduler=sched.state_dict(),
                history=history,
                best=score,
                stale=stale,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
            ),
            last,
        )
        print(name, history[-1], flush=True)
        if stale >= 5:
            break
    p = np.load(RUN / (name + ".npy"))
    m = metrics(matrix(y[va], p.argmax(1)))
    mask = y[va] < 3
    net.cpu().eval()
    net.load_state_dict(torch.load(best, weights_only=True, map_location="cpu"))
    sample = b[indices[va[:128]]], rr[va[:128]]
    with torch.no_grad():
        net(*sample)
        start = time.perf_counter()
        for _ in range(20):
            net(*sample)
        ms = 1000 * (time.perf_counter() - start) / 20
    save(
        REPORT / (name + ".json"),
        dict(
            settings=vars(args),
            history=history,
            parameters=sum(t.numel() for t in net.parameters()),
            device=str(device),
            torch=str(torch.__version__),
            bytes=best.stat().st_size,
            metrics=m,
            calibration=reliability(y[va][mask], p[mask]),
            validation=np.unique(g[va]),
            cpu_ms_batch128=ms,
        ),
    )
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    for i, ax in enumerate(axes):
        ax.plot(np.array(history)[:, 0], np.array(history)[:, i + 1], "o-", color="#13716f")
        ax.set(xlabel="Epoch", ylabel=["Training loss", "Validation macro F1"][i])
    fig.savefig(REPORT / (name + ".svg"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["cnn", "temporal", "hybrid"], default="cnn")
    parser.add_argument("--loss", choices=["ce", "weighted", "focal"], default="weighted")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=3)
    for flag in ["resume", "augment", "cpu"]:
        parser.add_argument("--" + flag, action="store_true")
    train(parser.parse_args())
