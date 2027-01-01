"""Cross-patient QRS retrieval. One vote per donor and per class."""

import numpy as np
from src.lqr_features import FIELDS

NAMES = FIELDS + ["ventricular", "third_v", "negative", "third_negative"]


def retrieve(desc, patient, bank):
    if desc.ndim != 2 or desc.shape[1] != 67 or not np.isfinite(desc).all() or not patient:
        raise ValueError("Invalid morphology input")
    patient = patient.removeprefix("icentia-")
    out = []
    for group in ("ventricular", "negative"):
        rows = bank[group]
        owners = np.array(rows["patients"])
        keep = owners != patient
        if len(set(owners)) != len(owners) or keep.sum() < 3:
            raise ValueError("Insufficient independent patients")
        vectors = np.asarray(rows["vectors"], np.float32)[keep]
        if vectors.shape != (keep.sum(), 2, 67) or not np.isfinite(vectors).all():
            raise ValueError("Invalid prototype bank")
        flat = vectors.reshape(-1, 67)
        pair = np.empty((len(desc), 2), np.float32)
        for start in range(0, len(desc), 512):
            part = desc[start : start + 512]
            sim = abs(part @ flat.T).reshape(len(part), -1, 2).max(2)
            pair[start : start + len(part)] = np.column_stack([sim.max(1), np.partition(sim, -3)[:, -3]])
        out.append(pair)
    return np.column_stack(out)
