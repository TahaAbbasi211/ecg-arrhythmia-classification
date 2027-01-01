"""Audit donor generalization, group threshold stability and retrieval ablation."""

from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from scripts.pic_train import calibrate, donors, dataset, train, retrieve, scores, GROUPS
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.research import REPORT, save


def donor_cv(d):
    folds = []
    for fit, test in GroupKFold(5).split(d["x"], d["y"], d["patient"]):
        model = train({n: a[fit] for n, a in d.items()})
        out = retrieve(d["x"][test], d["patient"][test], model)
        y = d["y"][test]
        row = dict(patients=np.unique(d["patient"][test]), beats=len(y))
        for c, name in enumerate(("N", "S")):
            ix = y != 1 - c
            row[name] = dict(
                projection=roc_auc_score(y[ix] == 2, out[ix, c]),
                retrieval=roc_auc_score(y[ix] == 2, out[ix, 2 + c] - out[ix, 4]),
            )
        folds.append(row)
    return folds


def diagnostics(d, cfg):
    t = retrieve(d["x"], d["patient"], cfg["model"])
    valid, group, local, transfer = scores(d["x"], d["ok"], t)
    y = (d["ref36"] == 2) & (d["ref54"] == 2)
    keys = d["patient"]
    rows = {}
    for name, value in (
        ("local", local),
        ("projection", local + 0.14 * np.tanh((t[:, 1] + 0.25) / 0.28) + 0.09 * np.tanh(t[:, 0] / 0.25)),
        ("full", local + transfer),
    ):
        limits, controls = calibrate(group[valid], value[valid], keys[valid], y[valid])
        if name == "full":
            np.testing.assert_allclose(limits, cfg["limits"])
        owners = np.array([r["owner"] for r in controls])
        alternative = np.ceil(np.array([r["runner_up"] for r in controls]) * 100) / 100 + 0.02
        # Removing any patient except the maximal negative owner leaves that limit fixed.
        loo = np.where(owners[group] == keys, alternative[group], limits[group])
        results = {}
        for arm, threshold in (
            ("fitted", limits[group]),
            ("leave_one_out", loo),
            ("leave_one_out_strict", loo + 0.08),
        ):
            active = valid & (value > threshold)
            results[arm] = dict(
                confirmed=int((active & y).sum()),
                helped=np.unique(keys[active & y]),
                failures=[
                    [
                        keys[i],
                        int(d["peaks"][i]),
                        GROUPS[group[i]],
                        *["NSVFQU"[d[n][i]] for n in ("ref36", "ref54")],
                    ]
                    for i in np.flatnonzero(active & ~y)
                ],
            )
        rows[name] = dict(limits=limits, results=results)
    return rows


if __name__ == "__main__":
    files = [Path("scripts/pic_diagnostics.py"), REPORT / "pic-frozen.json"]
    save(
        REPORT / "pic-diagnostics.json",
        dict(
            sources={f.as_posix(): digest(f) for f in files},
            donor_folds=donor_cv(donors()),
            ablation=diagnostics(dataset(), read("pic-frozen")),
        ),
    )
