"""Learn two morphology representatives per patient and build risk calibration rows."""

import numpy as np
import json
from pathlib import Path
from scripts.lqr_cache import read, groups, ROOT, REPORT, digest
from src.lqr import retrieve, NAMES
from src.research import save


def pair(d):
    # Average the dominant mode and the mode furthest from it, after polarity alignment.
    a = d[0]
    aligned = np.where((d @ a)[:, None] < 0, -d, d)

    def mean(u):
        m = u.mean(0)
        return m / max(np.linalg.norm(m), 1e-8)

    center = mean(aligned)
    a = aligned[np.argmax(aligned @ center)]
    b = aligned[np.argmin(abs(aligned @ a))]
    left = abs(aligned @ a) >= abs(aligned @ b)

    def summarize(ref, mask):
        if not mask.any():
            return ref
        rows = aligned[mask]
        return mean(np.where((rows @ ref)[:, None] < 0, -rows, rows))

    return np.round(np.stack([summarize(a, left), summarize(b, ~left)]).astype(float), 6)


def train(keys):
    bank = {n: dict(patients=[], vectors=[]) for n in ("ventricular", "negative")}
    for k in keys:
        d = read(k)
        stable = d["ref36"] == d["ref54"]
        for name, group in bank.items():
            ref = d["ref36"]
            mask = (ref == 2) if name == "ventricular" else np.isin(ref, [0, 1, 5])
            ids = np.flatnonzero(stable & mask)
            if not len(ids):
                continue
            if name == "negative":
                ids = ids[np.argsort(-d["x"][ids, 1], kind="stable")]
            else:
                ids = ids[np.argsort(d["x"][ids, 0] == 2, kind="stable")]
            group["vectors"].append(pair(d["d"][ids[:48]]))
            group["patients"].append(k)
    return bank


def dataset(keys, bank):
    rows = []
    for k in keys:
        d = read(k)
        keep = d["x"][:, 0] != 2
        x = d["x"][keep]
        z = retrieve(d["d"][keep], k, bank)
        rows.append(
            (
                np.column_stack([x, z]),
                np.repeat(k, len(x)),
                d["ref36"][keep],
                d["ref54"][keep],
                d["peaks"][keep],
            )
        )
    return dict(
        zip(("x", "owner", "a", "b", "peaks"), map(np.concatenate, zip(*rows, strict=True)), strict=True)
    )


def sources():
    files = [
        Path(n)
        for n in ("src/lqr.py", "src/lqr_features.py", "scripts/lqr_train.py", "scripts/lqr_cache.py")
    ]
    files.extend(
        REPORT / n for n in ("avd-results.json", "avd-confirmation-results.json", "avd-trees.json")
    )
    return {f.as_posix(): digest(f) for f in files}


if __name__ == "__main__":
    parts = groups()
    bank = train(parts["training"])
    path = REPORT / "lqr-bank.json"
    save(path, dict(fields=NAMES, bank=bank, sources=sources()))
    bank = json.loads(path.read_text())["bank"]
    for group in bank.values():
        group["vectors"] = np.asarray(group["vectors"], np.float32)
    print({k: len(r["patients"]) for k, r in bank.items()}, flush=True)
    for name, keys in parts.items():
        d = dataset(keys, bank)
        print(name, len(d["x"]), flush=True)
        np.savez(ROOT / f"grid-{name}.npz", **d, version=digest(path))
