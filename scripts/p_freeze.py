"""Refit the chosen DS1 and INCART network on all development subjects."""

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.p_train import SEEDS, WIDTH, development
from scripts.verify_assets import digest, verify
from src.p_hybrid import train, predict
from src.research import REPORT, RUN, save


def freeze():
    verify()
    d = development()
    choice = json.loads((REPORT / "p-selection.json").read_text())
    name = choice["chosen"]
    if name not in ("hybrid", "cnn_rr", "blend"):
        raise ValueError("No eligible hybrid")
    result = choice["models"][name]
    if not result["eligible"] or not json.loads((REPORT / "p-oof.json").read_text())["passed"]:
        raise ValueError("Development constraints failed")
    names = ["hybrid", "cnn_rr"] if name == "blend" else [name]
    mask = d["y"] < 2
    with np.load(RUN / "p-context.npz") as ctx:
        wave = ctx["wave"][mask]
        f = ctx["f"][mask]
    subjects = d["subjects"][d["rec"][mask]]
    models = []
    for family in names:
        for seed in SEEDS[family]:
            model = train(wave, f[:, : WIDTH[family]], d["y"][mask], subjects, seed)
            models.append(model)
            print(family, seed, model["history"][-1], flush=True)
    artifact = RUN / "p-frozen.pt"
    torch.save(models, artifact)
    restored = torch.load(artifact, map_location="cpu", weights_only=True)
    for a, b in zip(models, restored, strict=True):
        probe = wave[::80], f[::80, : a["width"]]
        np.testing.assert_array_equal(predict(a, *probe), predict(b, *probe))
    info = dict(
        name=name,
        setting=result["best"]["setting"],
        qrs_floor=result["qrs_floor"],
        baseline=digest(Path("export/ecg_model_v3.json")),
        sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        bytes=artifact.stat().st_size,
        training_subjects=len(np.unique(subjects)),
        training_counts=np.bincount(d["y"][mask]),
        parity_rows=len(wave[::80]),
        torch=str(torch.__version__),
        networks=[
            dict(
                width=m["width"],
                seed=m["seed"],
                parameters=sum(
                    v.numel() for k, v in m["model"].items() if k.endswith((".weight", ".bias"))
                ),
                loss=m["history"],
            )
            for m in models
        ],
    )
    save(REPORT / "p-frozen.json", info)
    pending = RUN / "p-locked.tmp"
    save(pending, info)
    pending.replace(RUN / "p-locked.json")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(2):
        freeze()
