"""Cross-fit only the calibration and audit sensitivity to correlation shifts."""

import numpy as np
from pathlib import Path
from scripts.cmr_cache import dataset
from scripts.cmr_freeze import fit, GroupKFold
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.cmr import scores, policy, FIELDS
from src.research import REPORT, save


def audit(d, cfg):
    valid, raw, u = scores(d["x"], d["ok"])
    z = raw[valid] - u[valid, None]
    y = (d["ref36"][valid] == 2) & (d["ref54"][valid] == 2)
    keys = d["patient"][valid]
    output = []
    for i, (train, test) in enumerate(GroupKFold(5).split(z, y, keys)):
        np.testing.assert_equal(np.unique(keys[test]), cfg["folds"][i]["patients"])
        model = fit(z[train], y[train], keys[train])
        margin = (z[test] - model["limits"]).max(1)
        prob = np.interp(margin, model["knots"], model["values"])
        keep = (margin > 0) & (prob >= 0.90)
        events = []
        for j in np.flatnonzero(keep):
            idx = np.flatnonzero(valid)[test[j]]
            events.append(
                dict(
                    patient=keys[test[j]],
                    peak=int(d["peaks"][idx]),
                    refs="".join("NSVFQU"[d["ref" + t][idx]] for t in ("36", "54")),
                )
            )
        output.append(dict(fold=i, limits=model["limits"], events=events))
    return output


def sensitivity(d, cfg):
    x = d["x"]
    n = len(x)
    grid = (np.arange(n), np.ones(n, int))

    def run(a):
        _, info = policy(grid, grid[0], a, d["ok"], cfg)
        accepted = info["active"]
        return dict(
            changes=accepted.sum(),
            patients=len(np.unique(d["patient"][accepted])),
            by_reference={t: np.bincount(d["ref" + t][accepted], minlength=6) for t in ("36", "54")},
        )

    results = dict(base=run(x))
    for name in ("v_affinity", "peer_affinity", "n_affinity", "qrs"):
        for shift in (-0.02, 0.02):
            trial = x.copy()
            ix = FIELDS.index(name)
            trial[:, ix] = (trial[:, ix] + shift).clip(-1, 1)
            results[f"{name}_{shift:+.2f}"] = run(trial)
    return results


if __name__ == "__main__":
    d = dataset()
    cfg = read("cmr-frozen")
    paths = [Path("scripts/cmr_diagnostics.py"), REPORT / "cmr-frozen.json"]
    save(
        REPORT / "cmr-diagnostics.json",
        dict(
            sources={p.as_posix(): digest(p) for p in paths},
            calibration=audit(d, cfg),
            sensitivity=sensitivity(d, cfg),
        ),
    )
