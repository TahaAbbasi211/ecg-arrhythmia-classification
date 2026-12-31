"""Set empirical risk limits without the three design cases and audit their stability."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.lav_cache import TARGETS, dataset
from scripts.verify_assets import digest
from src.lav import ROUTES, evidence
from src.lav_retrieval import retrieve
from src.research import save, REPORT


def sources():
    paths = [
        *[
            Path(f"src/{n}.py")
            for n in ("lav", "lav_features", "lav_retrieval", "vq", "vq_features", "rsn", "arr")
        ],
        *[Path(f"scripts/lav_{n}.py") for n in ("data", "cache", "bank", "train")],
        *[REPORT / f"{n}.json" for n in ("vq-frozen", "vq-results", "vq-repeat", "lav-bank")],
    ]
    return {p.as_posix(): digest(p) for p in paths}


def limits(score, valid, negative):
    worst = np.where(valid & negative[:, None], score, -np.inf).max(axis=0)
    if not np.isfinite(worst).all():
        raise ValueError("Insufficient negative controls")
    return (np.ceil(100 * worst) + 5) / 100


def fit(d, bank):
    people = d["patient"]
    other = ~np.isin(people, TARGETS)
    if set(TARGETS) & set(bank["patient"]):
        raise ValueError("Design patient in archive")
    d = dict(d, **retrieve(d, people, bank))
    score, valid = evidence(d)
    unsafe = (d["ref36"] != 2) | (d["ref54"] != 2)
    negative = other & unsafe
    cutoff = limits(score, valid, negative)
    accepted = (valid & (score > cutoff)).any(axis=1)
    if (accepted & unsafe).any():
        raise ValueError("Unsafe development changes")
    # Omit one patient only from the threshold fit. Keep the archive fixed.
    omitted = np.zeros(len(people), bool)
    for k in np.unique(people[other & valid.any(axis=1)]):
        held = people == k
        local = limits(score, valid, negative & ~held)
        omitted[held] = (valid[held] & (score[held] > local)).any(axis=1)
    # A different stress test removes one donor with fixed limits, rerunning retrieval.
    eligible = valid.any(axis=1)
    small = {k: v[eligible] for k, v in d.items()}
    retained = accepted[eligible].copy()
    harms = np.zeros(len(retained), bool)
    donors = np.asarray(bank["patient"])
    archive = {k: np.asarray(v) for k, v in bank.items()}
    for donor in np.unique(donors):
        reduced = {k: v[donors != donor] for k, v in archive.items()}
        alt = retrieve(small, small["patient"], reduced)
        trial, mask = evidence(dict(small, **alt))
        selected = (mask & (trial > cutoff)).any(axis=1)
        retained &= selected
        harms |= selected & unsafe[eligible]
    return dict(
        sources=sources(),
        routes=ROUTES,
        limits=cutoff,
        excluded=TARGETS,
        calibration_patients=len(np.unique(people[other])),
        negative_patients=[len(np.unique(people[negative & m])) for m in valid.T],
        threshold_omission=dict(
            changes=int(omitted.sum()),
            unsafe=int((omitted & unsafe).sum()),
            patients=np.unique(people[omitted & unsafe]),
            references=np.bincount(d["ref36"][omitted], minlength=6),
        ),
        donor_omission=dict(
            donors=len(np.unique(donors)),
            ever_unsafe=int(harms.sum()),
            always_retained=small["peaks"][retained],
            patients=small["patient"][retained],
        ),
    )


if __name__ == "__main__":
    frozen = fit(dataset(), read("lav-bank"))
    save(REPORT / "lav-frozen.json", frozen)
    print({k: v for k, v in frozen.items() if k != "sources"})
