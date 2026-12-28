"""Freeze the three ensembles and independent patient calibration before testing."""

from pathlib import Path
import json
import numpy as np
from scripts.encoder_lopo import groups
from scripts.dig_cache import parts
from scripts.mst_train import SEEDS, collect
from scripts.verify_assets import digest
from src.mst_policy import calibrate, decide
from src.research import REPORT, RUN, save


def protocol():
    inputs = [
        REPORT / "encoder-ssl.json",
        REPORT / "encoder-records.json",
        REPORT / "encoder-summary.json",
        REPORT / "dig-frozen.json",
        Path("src/domain_guard.py"),
        Path("src/encoder_features.py"),
        Path("src/mst_policy.py"),
        Path("src/mst_model.py"),
        Path("src/mst_features.py"),
        Path("scripts/mst_train.py"),
        Path("scripts/mst_cache.py"),
        Path("scripts/mst_freeze.py"),
    ]
    people = {item: name for name, items in groups().items() for item in items}
    seen = set()
    units = {}
    for group, items in parts().items():
        names = {people[item] for item in items}
        group = "ltstdb" if group.startswith("ltstdb") else group
        if group in units:
            if sorted(names) != units[group]:
                raise ValueError("Inconsistent repeat population")
            continue
        if seen & names:
            raise ValueError("Overlapping patients")
        units[group] = sorted(names)
        seen.update(names)
    if units["target"] != ["svdb-852"]:
        raise ValueError("Unexpected target")
    return dict(
        patients=units,
        sources={p.as_posix(): digest(p) for p in inputs},
        seeds=list(SEEDS),
        calibration="calibrate",
        training="fit",
        tolerance=[36, 54],
    )


if __name__ == "__main__":
    import torch
    from src.mst_model import MODES, restore, predict

    torch.set_num_threads(1)
    cfg = protocol()
    data = {name: collect(name) for name in ("fit", "calibrate")}
    families = {}
    for mode in MODES:
        model = json.loads((RUN / f"mst-{mode}.json").read_text())
        if [(s["seed"], s["mode"]) for s in model["family"]] != [(seed, mode) for seed in SEEDS]:
            raise ValueError("Wrong model family")
        ensemble = [restore(s) for s in model["family"]]
        values = {}
        for name, (w, x, y, u) in data.items():
            values[name] = predict(w, x, ensemble, model["center"], model["scale"])
            with np.load(RUN / f"mst-{mode}-{name}.npz") as r:
                np.testing.assert_array_equal(y, r["y"])
                np.testing.assert_array_equal(u, r["u"])
                np.testing.assert_allclose(values[name], r["logits"], atol=2e-5)
        model["calibration"] = calibrate(values["calibrate"], *data["calibrate"][2:])
        print(mode, model["calibration"], flush=True)
        for name, (_, x, y, u) in data.items():
            _, _, _, route = decide(
                np.full(len(y), 2),
                np.ones(len(y), bool),
                np.arange(len(y)),
                x,
                values[name],
                model["calibration"],
            )
            print(name, np.bincount(y[route != 0], minlength=6), flush=True)
        families[mode] = model
    save(REPORT / "mst-frozen.json", dict(protocol=cfg, models=families))
