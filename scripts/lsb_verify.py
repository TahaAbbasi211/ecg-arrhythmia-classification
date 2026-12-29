"""Audit previous conflict peaks directly against source annotations and two ECG leads."""

from pathlib import Path
from hashlib import sha256
import numpy as np
import wfdb
from scripts.ccm_cache import cache
from scripts.ccm_followup import settings
from scripts.verify_assets import digest
from src.ccm_guard import evaluate
from src.datasets import spec
from src.research import REPORT, save


def normalized(raw, pos, lo, hi):
    index = pos[:, None] + np.arange(lo, hi)
    x = raw[np.clip(index, 0, len(raw) - 1)]
    x -= x.mean(1, keepdims=True)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)


def compare(raw, pos, queries, codes, lo, hi):
    query = normalized(raw, pos[queries], lo, hi)
    # A common alignment for both leads. Exclude all conflict beats from every bank.
    sims = np.stack(
        [np.einsum("ial,jal->ijl", query, normalized(raw, pos + lag, lo, hi)) for lag in range(-4, 5)]
    )
    aligned = np.take_along_axis(sims, sims.mean(-1).argmax(0)[None, :, :, None], axis=0)[0]
    valid = (pos + lo >= 4) & (pos + hi + 4 <= len(raw))
    valid[queries] = False
    out = []
    for scores in aligned:
        result = {}
        for c, label in enumerate("NSV"):
            bank = scores[valid & (codes == c)]
            if len(bank) < 5:
                raise ValueError("Insufficient independent prototypes")
            best = bank[np.argsort(-bank.mean(1))[:5]]
            result[label] = np.median(best, axis=0)
        out.append(result)
    return out


def verify():
    db = spec("svdb")
    path = Path(db["path"]) / "852"
    hashes = {}
    for ext in (".hea", ".dat", ".atr"):
        file = path.with_suffix(ext)
        hashes[file.name] = sha256(file.read_bytes()).hexdigest()
        if hashes[file.name] != db["sha256"][file.name]:
            raise ValueError("Source digest mismatch")
    f = wfdb.rdrecord(str(path))
    ann = wfdb.rdann(str(path), "atr")
    with np.load(cache("svdb", "852")) as data:
        a = dict(data)
    policies, s = evaluate(a, "svdb-852", settings()[0])
    idx = np.flatnonzero(a["keep"])
    pos = np.rint(a["p"][idx] * f.fs / 360).astype(int)
    queries = np.searchsorted(idx, a["idx"][s["route"] == 2])
    if len(queries) != 3:
        raise ValueError("Changed prior conflicts")
    votes = {
        k: compare(f.p_signal, pos, queries, policies["full"][idx], lo, hi)
        for k, lo, hi in (("qrs", -11, 15), ("wide", -40, 50))
    }
    rows = []
    for j, i in enumerate(queries):
        # Never pass the annotation symbol or the matching time into inference.
        ref = np.flatnonzero(np.abs(ann.sample - pos[i]) <= 0.10 * f.fs)
        if len(ref) != 1:
            raise ValueError("Ambiguous match")
        k = int(ref[0])
        delta = int(ann.sample[k] - pos[i])
        rows.append(
            dict(
                peak_360hz=int(a["p"][idx[i]]),
                native=int(pos[i]),
                reference=int(ann.sample[k]),
                symbol=ann.symbol[k],
                offset_ms=1000 * delta / f.fs,
                **{name: value[j] for name, value in votes.items()},
            )
        )
    return dict(records=rows, fs=f.fs, hashes=hashes, source=digest(Path("scripts/lsb_verify.py")))


if __name__ == "__main__":
    result = verify()
    save(REPORT / "lsb-852.json", result)
    for r in result["records"]:
        print(r)
