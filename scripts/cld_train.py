"""Fit patient-level morphology prototypes and calibrate only on previous patients."""

from pathlib import Path
import numpy as np
from scripts.cld_cache import TARGETS, digest, REPORT
from scripts.cld_data import development, dataset
from scripts.cld_reserve import FILE
from src.cld import FIELDS, MODES, ROUTES, embedding, components, adjusted, decide
from src.research import save


def sources():
    files = [
        FILE,
        Path("src/cld.py"),
        Path("src/cmr.py"),
        Path("src/ncv.py"),
        *[Path(f"scripts/cld_{n}.py") for n in ("data", "train", "reserve", "cache")],
        *[REPORT / f"ncv-{n}.json" for n in ("results", "confirmation", "frozen")],
    ]
    return {p.as_posix(): digest(p) for p in files}


def prototypes(points):
    """Split high-dispersion clouds along their widest coordinate."""
    parts = [points]
    while len(parts) < 3:
        spread = np.array([np.std(a, axis=0) for a in parts])
        i, j = np.unravel_index(spread.argmax(), spread.shape)
        if spread[i, j] < 0.28 or len(parts[i]) < 4:
            break
        a = parts.pop(i)
        parts.extend(np.array_split(a[np.argsort(a[:, j], kind="stable")], 2))
    return np.round([np.median(a, axis=0) for a in parts], 5)


def learn(data):
    x, k = data["x"], data["patient"]
    f = dict(zip(FIELDS, x.T, strict=True))
    valid = (
        ~np.isin(k, TARGETS)
        & np.isfinite(x).all(1)
        & (f["rate"] > 0.4)
        & (f["noise"] < 0.03)
        & (f["amp"] > 0.25)
    )
    valid &= (data["ref36"] == data["ref54"]) & (data["ref36"] <= 2)
    bank = {}
    for name, label in (("control", False), ("ventricular", True)):
        ix = valid & ((data["ref36"] == 2) == label)
        centers, owners = [], []
        z = embedding(x[ix])
        people = k[ix]
        for owner in np.unique(people):
            c = prototypes(z[people == owner])
            centers.extend(c.tolist())
            owners.extend([str(owner)] * len(c))
        bank[name] = dict(centers=centers, owners=owners)
    return bank


def limits(d, control, mode):
    mask = d["valid"] & control[:, None]
    worst = np.where(mask, adjusted(d, mode), -np.inf).max(0)
    if not np.isfinite(worst).all():
        raise ValueError("Missing controls")
    if mode == "pooled":
        worst[:] = worst.max()
    return np.maximum(0.85, np.ceil(worst * 100) / 100 + 0.05)


def fit(data):
    k = data["patient"]
    bank = learn(data)
    d = components(data["x"], data["ok"], k, bank)
    bad = (data["ref36"] != 2) | (data["ref54"] != 2)
    cutoffs = {m: limits(d, bad, m) for m in MODES}

    def counts(mask):
        return dict(
            total=mask.sum(),
            patients=len(np.unique(k[mask])),
            errors=bad[mask].sum(),
            targets={t: np.sum(mask & (k == t)) for t in TARGETS},
        )

    arms = {m: counts(decide(d, cutoffs[m], m)["active"]) for m in MODES}
    excluded = limits(d, bad & ~np.isin(k, TARGETS), "adaptive")
    owners = np.unique(k[bad])
    loo = decide(d, cutoffs["adaptive"])["active"].copy()
    # Only the patients defining a route maximum can change its limit.
    maxima = np.where(d["valid"] & bad[:, None], adjusted(d, "adaptive"), -np.inf).argmax(0)
    for owner in np.unique(k[maxima]):
        alt = limits(d, bad & (k != owner), "adaptive")
        ix = k == owner
        loo[ix] = decide({n: a[ix] for n, a in d.items()}, alt)["active"]
    return dict(
        routes=ROUTES,
        bank=bank,
        limits=cutoffs,
        controls=len(owners),
        arms=arms,
        without_targets=counts(decide(d, excluded)["active"]),
        leave_one_out=counts(loo),
        sources=sources(),
    )


if __name__ == "__main__":
    cfg = fit(dataset(development()))
    print(cfg["arms"], cfg["limits"], cfg["leave_one_out"])
    save(REPORT / "cld-frozen.json", cfg)
