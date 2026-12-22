"""Rebuild the frozen DS1 binary forests. Save numeric arrays only."""

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.s_study import development_data
from scripts.verify_assets import digest, verify
from src.research import REPORT, RUN, save
from src.s_specialist import context, design, grouped_features, train, forest_score

CONFIG = Path("configs/s-specialist.json")
ARTIFACT = RUN / "s-specialist.npz"


def freeze():
    verify()
    cfg = json.loads(CONFIG.read_text())
    pick = json.loads((REPORT / "s-development.json").read_text())["ranking"][0]
    if not pick["qualified"] or any(cfg[k] != pick[k] for k in ("models", "threshold", "stability")):
        raise ValueError("Frozen choice differs from development result")
    if cfg["base"] != digest(Path("export/ecg_model_v3.json")):
        raise ValueError("Unexpected deployment model")
    data = development_data()
    x, y, g = data["dx"], data["dy"], data["dg"]
    z = grouped_features(x, g, context)
    payload = {}
    for name in cfg["models"]:
        f = design(name, x, z)
        model = train(name, f, y)
        nodes = []
        roots = []
        offset = 0
        for tree in model.estimators_:
            t = tree.tree_
            roots.append(offset)
            nodes.append(
                np.column_stack(
                    (
                        t.feature,
                        t.threshold,
                        t.children_left + offset,
                        t.children_right + offset,
                        t.value[:, 0, 1],
                    )
                )
            )
            offset += t.node_count
        payload[name] = np.vstack(nodes)
        payload[name + "_roots"] = np.array(roots, dtype=np.int32)
        np.testing.assert_allclose(
            forest_score(payload, name, f), model.predict_proba(f)[:, 1], rtol=0, atol=1e-12
        )
    np.savez_compressed(ARTIFACT, **payload)
    save(
        REPORT / "s-freeze.json",
        dict(
            config=cfg,
            config_sha256=digest(CONFIG),
            sha256=hashlib.sha256(ARTIFACT.read_bytes()).hexdigest(),
            bytes=ARTIFACT.stat().st_size,
            training_counts=np.bincount(y)[:2],
            parity_rows=len(y),
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(2):
        freeze()
