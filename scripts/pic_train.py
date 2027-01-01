"""Fit on donor patients and calibrate the worst non-V beat per development patient and group."""

from pathlib import Path
import json
import numpy as np
from scripts.pic_data import FILE, development, reserve
from scripts.pic_cache import dataset, TARGETS
from scripts.nqr_donors import donors
from scripts.verify_assets import digest
from src.pic_model import train, retrieve
from src.pic import scores, GROUPS
from src.research import REPORT, save


def sources():
    files = [FILE, Path("scripts/nqr_donors.py"), Path("src/nqr_model.py"), Path("src/cmr_features.py")]
    files.extend(Path(f"scripts/pic_{n}.py") for n in ("data", "cache", "train"))
    files.extend([Path("src/pic_model.py"), Path("src/pic.py")])
    files.extend(REPORT / f"cmr-{n}.json" for n in ("replication", "results", "frozen", "extension"))
    return {f.as_posix(): digest(f) for f in files}


def split(model):
    old = development()
    new = json.loads(FILE.read_text())
    if reserve(old, (18, 16, 6)) != new:
        raise ValueError("Changed reservation")
    new = new["records"]
    donor_ids = set().union(*(b["patient"] for b in model["banks"]))
    ids = [*old, *new]
    hashes = [r["hashes"]["dat"] for r in [*old.values(), *new.values()]]
    if donor_ids.intersection(ids) or len(set(ids)) != len(ids) or len(set(hashes)) != len(ids):
        raise ValueError("Patient or waveform overlap")
    return old, new


def calibrate(group, z, keys, confirmed):
    limits = []
    controls = []
    for j in range(len(GROUPS)):
        ix = (group == j) & ~confirmed
        owners, idx = np.unique(keys[ix], return_inverse=True)
        if len(owners) < 30:
            raise ValueError("Insufficient control patients")
        maxima = np.full(len(owners), -np.inf)
        np.maximum.at(maxima, idx, z[ix])
        limit = np.ceil(maxima.max() * 100) / 100 + 0.02
        if not np.isfinite(limit):
            raise ValueError("Invalid control margin")
        limits.append(limit)
        controls.append(
            dict(
                patients=len(owners),
                beats=ix.sum(),
                maximum=maxima.max(),
                runner_up=np.sort(maxima)[-2],
                owner=owners[maxima.argmax()],
            )
        )
    return np.array(limits), controls


def fit(d, model):
    t = retrieve(d["x"], d["patient"], model)
    valid, group, local, transfer = scores(d["x"], d["ok"], t)
    y = (d["ref36"] == 2) & (d["ref54"] == 2)
    limits, controls = calibrate(group[valid], (local + transfer)[valid], d["patient"][valid], y[valid])
    selected = valid & (local + transfer > limits[group])
    if (selected & ~y).any():
        raise ValueError("Unconfirmed change")
    print(limits, np.unique(d["patient"][selected], return_counts=True))
    return dict(
        model=model, groups=GROUPS, limits=limits, controls=controls, targets=TARGETS, sources=sources()
    )


if __name__ == "__main__":
    model = train(donors())
    split(model)
    save(REPORT / "pic-frozen.json", fit(dataset(), model))
