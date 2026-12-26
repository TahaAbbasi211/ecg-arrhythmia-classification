"""Cross-fit masked ECG encoders without exposing held-out patients to pretraining."""

import argparse
import time
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from scripts.ns_train import data
from src.research import REPORT, RUN, save
from src.vf_ssl import inputs, predict, restore, train

CONFIG = dict(
    full={},
    replicate=dict(seed=73),
    ssl_only=dict(invariant=False),
    adversary_only=dict(ssl=False),
    scratch=dict(ssl=False, invariant=False),
)


CONFIG.update({f"tri_{name}": dict(**options, tri=True) for name, options in CONFIG.items()})


CONFIG.update(tri_align=dict(tri=True, align=True), tri_align73=dict(tri=True, align=True, seed=73))


def prepare(d):
    with np.load(RUN / "p-development.npz") as f:
        beats = f["b"]
    features = np.load(RUN / "fusion-x.npy", mmap_mode="r")
    w = np.empty((len(beats), 2, 96), np.float32)
    x = np.empty((len(beats), 22), np.float32)
    for rec in np.unique(d["rec"]):
        j = d["rec"] == rec
        w[j], x[j] = inputs(beats[j], features[j])
    return w, x


def probe(z, patient):
    """Diagnose V identity leakage using class-balanced, chronological nearest centroids."""
    names, counts = np.unique(patient, return_counts=True)
    names = names[counts >= 40]
    if len(names) < 2:
        return None
    samples = [z[patient == name] for name in names]
    centers = np.stack([s[:20].mean(0) for s in samples])
    test = np.stack([s[-20:] for s in samples])
    dist = ((test[:, :, None] - centers) ** 2).sum(-1)
    return dict(
        patients=len(names),
        accuracy=float(np.mean(dist.argmin(-1) == np.arange(len(names))[:, None])),
        chance=1 / len(names),
    )


def fit(name, d, w, x):
    y = d["y"]
    patient = d["id"]
    source = np.char.startswith(patient, "incartdb-")
    use = np.isin(y, [2, 3]) | np.isin(np.load(RUN / "vf-oof.npy").argmax(1), [2, 3])
    tri = CONFIG[name].get("tri", False)
    scores = np.full((len(y), 3) if tri else len(y), np.nan)
    folds = []
    for part in (0, 1, 2, 3, "mitdb", "incartdb", None):
        start = time.perf_counter()
        if part is None:
            test = np.zeros(len(y), bool)
        elif isinstance(part, str):
            test = source == (part == "incartdb")
        else:
            test = d["fold"] == part
        tr = ~test
        if set(patient[tr]) & set(patient[test]):
            raise ValueError("Held-out patient in pretraining")
        state = train(w[tr], x[tr], y[tr], patient[tr], **CONFIG[name])
        net = restore(state)
        row = dict(
            fold=part,
            train=np.unique(patient[tr]),
            test=np.unique(patient[test]),
            counts=np.bincount(y[tr], minlength=6),
            reconstruction=state["reconstruction"],
            history=state["history"],
        )
        if part is None:
            file = RUN / f"vfs-{name}.pt"
            torch.save(state, file)
            saved = torch.load(file, map_location="cpu", weights_only=True)
            np.testing.assert_array_equal(
                predict(net, state, w[use], x[use])[0], predict(restore(saved), saved, w[use], x[use])[0]
            )
        else:
            j = use & test
            p, z = predict(net, state, w[j], x[j])
            valid = np.isin(y[j], [2, 3])
            row["AP"] = float(
                average_precision_score(y[j][valid] == 3, p[valid, 1] if tri else p[valid])
            )
            v = y[j] == 2
            row["probe"] = probe(z[v], patient[j][v])
            if not isinstance(part, str):
                scores[j] = p
        folds.append(row)
        print(
            name,
            part,
            round(time.perf_counter() - start, 1),
            row.get("AP"),
            row.get("probe"),
            flush=True,
        )
    if not np.isfinite(scores[use]).all():
        raise ValueError("Missing validation scores")
    np.savez(RUN / f"vfs-{name}.npz", use=use, scores=scores[use])
    m = np.isin(y, [2, 3])
    save(
        REPORT / f"vfs-{name}.json",
        dict(
            torch=str(torch.__version__),
            parameters=sum(p.numel() for p in net.parameters()),
            options={k: state[k] for k in ("seed", "ssl", "invariant")},
            **({"alignment": True} if state["align"] else {}),
            folds=folds,
            AP=average_precision_score(y[m] == 3, scores[m, 1] if tri else scores[m]),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=CONFIG)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1):
        d = data()
        w, x = prepare(d)
        print("Input windows", len(w), flush=True)
        for name in parser.parse_args().models:
            fit(name, d, w, x)
