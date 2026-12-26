"""Learn a patient-balanced V/F metric and score local prototypes out of fold."""

import json
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.vfm_train import development_inputs
from scripts.verify_assets import digest
from src.research import REPORT, RUN, save
from src.vf_adapt import encode, learn, evidence
from src.vf_moe import route
from src.vfr_policy import correct


def baseline(d, vf, use, block):
    gate = json.loads((REPORT / "vfm-frozen.json").read_text())
    parent = json.loads((REPORT / "vfr-frozen.json").read_text())
    if parent["parent"] != digest(REPORT / "vfm-frozen.json"):
        raise ValueError("Mixture changed")
    scores = []
    for name in ("full", "replicate"):
        with np.load(RUN / f"vfr-{name}.npz") as f:
            expected = use | np.isin(d["y"], [2, 3])
            np.testing.assert_array_equal(expected, f["use"])
            scores.append(f["scores"][use[expected], 0])
    moe = route(block, 360, gate)[0]["moe"]
    previous = correct(moe, vf[use], *scores, parent["rule"])
    return previous, moe, np.mean(scores, axis=0)


def main():
    d, vf, use, block, _, _ = development_inputs()
    previous, moe, neural = baseline(d, vf, use, block)
    with np.load(RUN / "p-development.npz") as f:
        beats = f["b"]
    qrs = np.load(RUN / "fusion-x.npy", mmap_mode="r")
    x = np.empty((len(beats), 32))
    for rec in np.unique(d["rec"]):
        idx = d["rec"] == rec
        x[idx] = encode(beats[idx], qrs[idx])
    y = d["y"]
    hybrid = block["hybrid"]
    folds = []
    out = {k: np.full(use.sum(), np.nan) for k in ("local", "uniform", "static", "nv", "nf", "ready")}
    for part in [0, 1, 2, 3, None]:
        test = (d["fold"] == part) if part is not None else np.zeros(len(y), bool)
        tr = (~test) & np.isin(y, [2, 3])
        if set(d["id"][test]) & set(d["id"][tr]):
            raise ValueError("Patient leakage")
        model = learn(x[tr], y[tr], d["id"][tr])
        folds.append(
            dict(
                fold=part,
                train=np.unique(d["id"][tr]),
                test=np.unique(d["id"][test]),
                counts=np.bincount(y[tr], minlength=4),
            )
        )
        for rec in np.unique(d["rec"][test & use]):
            idx = (d["rec"] == rec) & use
            j = idx[use]
            stats = evidence(x[idx], previous[j], hybrid[j], vf[idx], neural[j], model)
            for name in out:
                out[name][j] = stats[name]
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Incomplete predictions")
    save(
        REPORT / "vfa-training.json",
        dict(folds=folds, model=model, parent=digest(REPORT / "vfr-frozen.json")),
    )
    np.savez(
        RUN / "vfa-oof.npz",
        use=use,
        previous=previous,
        moe=moe,
        hybrid=hybrid,
        vf=vf[use],
        neural=neural,
        **out,
    )
    print("Eligible", len(previous), "supported", out["ready"].sum())


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
