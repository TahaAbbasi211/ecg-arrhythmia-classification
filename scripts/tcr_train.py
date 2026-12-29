"""Separate groups for contrastive training, probability calibration and risk control."""

from hashlib import sha256
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.tcr_cache import items, group, model, cache
from scripts.verify_assets import digest
from scripts.dro_report import read
from src.research import REPORT, save
from src.tcr import MODES, context, fit, cutoff, design, selective, expit


@lru_cache(None)
def encoder():
    data = read("tcr-encoder")
    if any(digest(Path(path)) != sha for path, sha in data["sources"].items()):
        raise ValueError("Changed encoder sources")
    return data


def protocol():
    source = model()["protocol"]
    ordered = sorted(source["calibration"], key=lambda n: sha256(("tcr/" + n).encode()).hexdigest())
    roles = dict(
        fit=source["fit"],
        calibration=ordered[::2],
        risk=ordered[1::2],
        held=source["held"],
        target=source["target"],
    )
    ids = sum(roles.values(), [])
    if (
        encoder()["people"] != roles["fit"]
        or len(ids) != len(set(ids))
        or set(ids) != {group(i) for i in items()}
    ):
        raise ValueError("Overlapping roles")
    paths = [
        REPORT / "tcr-encoder.json",
        REPORT / "mve-records.json",
        Path("src/tcr.py"),
        Path("scripts/tcr_train.py"),
    ]
    return dict(**roles, sources={path.as_posix(): digest(path) for path in paths})


def extract(item):
    with np.load(cache(*item)) as f:
        if not len(f["idx"]):
            return None
        a = dict(f)
    h = context(a, encoder())
    y = a["y"][a["idx"]]
    return design(a, h), y, np.repeat(group(item), len(y)), a["votes"], a["x"], h


def train():
    info = protocol()
    people = info["fit"] + info["calibration"] + info["risk"]
    jobs = [item for item in items() if group(item) in people]
    with ProcessPoolExecutor(4) as pool:
        rows = [r for r in pool.map(extract, jobs, chunksize=8) if r is not None]
    a, y, u, v, x, h = [np.concatenate(col) for col in zip(*rows, strict=True)]
    cal = np.isin(u, info["calibration"])
    risk = np.isin(u, info["risk"])
    print(
        "cal",
        cal.sum(),
        len(set(u[cal])),
        np.bincount(y[cal]),
        "risk",
        risk.sum(),
        len(set(u[risk])),
        np.bincount(y[risk]),
    )
    weights = {name: fit(a[cal], y[cal], u[cal], name) for name in MODES}
    s = selective(dict(votes=v, x=x), h, expit(a @ weights["adaptive"]))
    policy = cutoff(info["risk"], u[risk], y[risk], s[risk])
    dev = s[(y != 1) & ~risk].max(initial=0)
    policy["dev_limit"] = dev
    policy["limit"] = max(dev, policy["limit"])
    print(weights, policy)
    print("selected", np.bincount(y[s > policy["limit"]]), len(set(u[s > policy["limit"]])))
    return dict(protocol=info, weights=weights, risk=policy)


if __name__ == "__main__":
    save(REPORT / "tcr-frozen.json", train())
