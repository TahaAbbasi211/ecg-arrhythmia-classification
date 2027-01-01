"""Evaluate the frozen component ablations and group-specific risk on both unseen samples."""

from pathlib import Path
import numpy as np
from scripts.pic_cache import residual, read
from scripts.verify_assets import digest
from src.pic import scores, GROUPS
from src.pic_model import retrieve
from src.research import REPORT, save


def summarize(rows, model, ablations):
    base, extra = read("cmr-frozen"), read("cmr-extension")
    data = [residual(k, base, extra)[0] for k in rows]
    d = {n: np.concatenate([r[n] for r in data]) for n in data[0]}
    t = retrieve(d["x"], d["patient"], model)
    valid, group, local, transfer = scores(d["x"], d["ok"], t)
    y = (d["ref36"] == 2) & (d["ref54"] == 2)
    keys = d["patient"]
    methods = {}
    for name, value in (
        ("local", local),
        ("projection", local + 0.14 * np.tanh((t[:, 1] + 0.25) / 0.28) + 0.09 * np.tanh(t[:, 0] / 0.25)),
        ("full", local + transfer),
    ):
        limits = np.asarray(ablations[name]["limits"])
        margin = value - limits[group]
        active = valid & (margin > 0)
        if name == "full":
            for k, row in rows.items():
                np.testing.assert_equal(d["peaks"][active & (keys == k)], row["changes"])
        methods[name] = {}
        for j, label in enumerate(GROUPS):
            mask = group == j
            changed = mask & active
            methods[name][label] = dict(
                eligible=(mask & valid).sum(),
                missed=(mask & y).sum(),
                correct=(changed & y).sum(),
                other=(changed & ~y).sum(),
                helped=np.unique(keys[changed & y]),
                references={
                    tol: np.bincount(d["ref" + tol][changed], minlength=6) for tol in ("36", "54")
                },
            )
    return methods


if __name__ == "__main__":
    cfg = read("pic-frozen")
    d = read("pic-diagnostics")["ablation"]
    groups = dict(
        held=read("pic-results")["records"]["held"], replication=read("pic-replication")["records"]
    )
    files = [
        Path("scripts/pic_comparison.py"),
        *[REPORT / f"pic-{n}.json" for n in ("diagnostics", "results", "replication")],
    ]
    save(
        REPORT / "pic-comparison.json",
        dict(
            sources={f.as_posix(): digest(f) for f in files},
            groups={role: summarize(rows, cfg["model"], d) for role, rows in groups.items()},
        ),
    )
