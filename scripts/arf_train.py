"""Calibrate per-person negative maxima and stress the frozen retrieval and limits."""

from pathlib import Path
import numpy as np
from scripts.arf_cache import TARGETS, dataset
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.arf import evidence, ROUTES
from src.lav_retrieval import retrieve
from src.research import save, REPORT


def sources():
    paths = [
        *[
            Path(f"src/{n}.py")
            for n in ("arf", "lav", "lav_features", "lav_retrieval", "vq", "vq_features")
        ],
        *[Path(f"scripts/arf_{n}.py") for n in ("cache", "train", "data")],
        *[REPORT / f"lav-{n}.json" for n in ("results", "bank", "frozen")],
    ]
    return {p.as_posix(): digest(p) for p in paths}


def limits(maxima):
    worst = maxima.max(axis=0)
    if not np.isfinite(worst).all():
        raise ValueError("Missing calibration group")
    return (np.ceil(100 * worst) + 10) / 100


def fit(d, bank):
    ids = d["patient"]
    groups, index, counts = np.unique(ids, return_inverse=True, return_counts=True)
    other = ~np.isin(groups, TARGETS)
    burden = counts[index]
    score, valid, _, _, _ = evidence(d, burden)
    negative = (d["ref36"] != 2) | (d["ref54"] != 2)
    maxima = np.full((len(groups), len(ROUTES)), -np.inf)
    np.maximum.at(maxima, index, np.where(valid & negative[:, None], score, -np.inf))
    cutoff = limits(maxima[other])
    accepted = (valid & (score > cutoff)).any(axis=1)
    if (negative & accepted).any():
        raise ValueError("Unconfirmed change")
    # Leave one calibration patient out, retaining the original fixed archive.
    held = np.stack([limits(maxima[other & (groups != k)]) for k in groups])
    selected = other[index] & (valid & (score > held[index])).any(axis=1)
    # Vary only the new retrieval stage on the fixed residual grid.
    eligible = valid.any(axis=1)
    small = {k: v[eligible] for k, v in d.items()}
    archive = {k: np.asarray(v) for k, v in bank.items()}
    donors = archive["patient"]
    stable = accepted[eligible].copy()
    unsafe = np.zeros(len(stable), bool)
    for k in np.unique(donors):
        reduced = {key: v[donors != k] for key, v in archive.items()}
        alt = retrieve(small, small["patient"], reduced)
        trial, allowed, *_ = evidence(dict(small, **alt), burden[eligible])
        active = (allowed & (trial > cutoff)).any(axis=1)
        stable &= active
        unsafe |= negative[eligible] & active
    return dict(
        sources=sources(),
        routes=ROUTES,
        limits=cutoff,
        excluded=TARGETS,
        calibration_patients=int(other.sum()),
        maxima={
            name: np.sort(m[np.isfinite(m)]) for name, m in zip(ROUTES, maxima[other].T, strict=True)
        },
        threshold_omission=dict(
            changes=int(selected.sum()),
            unsafe=int((selected & negative).sum()),
            patients=np.unique(ids[selected & negative]),
            minimum=held.min(axis=0),
        ),
        donor_omission=dict(
            donors=len(np.unique(donors)),
            ever_unsafe=int(unsafe.sum()),
            always_retained=small["peaks"][stable],
            patients=small["patient"][stable],
        ),
    )


if __name__ == "__main__":
    frozen = fit(dataset(), read("lav-bank"))
    save(REPORT / "arf-frozen.json", frozen)
    print({k: v for k, v in frozen.items() if k != "sources"})
