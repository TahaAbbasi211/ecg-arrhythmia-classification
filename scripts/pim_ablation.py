"""Descriptive calibration-patient comparisons, with no rescue threshold selection."""

from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from scripts.dro_report import read
from scripts.mvr_train import dataset
from scripts.pim_train import fit_encoder
from scripts.verify_assets import digest
from src.pim import encode
from src.research import REPORT, save


def describe(model, cal):
    x, y, u = cal
    code, prob = encode(x, model)
    stats = {}
    for j, c in enumerate("SV", 1):
        means, auc = [], []
        for k in sorted(set(u[y == j])):
            mask = u == k
            truth = y[mask] == j
            if min(truth.sum(), (~truth).sum()) < 10:
                continue
            means.append(code[mask][truth].mean(0))
            auc.append(roc_auc_score(truth, prob[c][mask]))
        stats[c] = dict(
            patients=len(auc),
            dispersion=float(np.var(means, axis=0).mean()),
            mean_auc=float(np.mean(auc)),
            p10_auc=float(np.quantile(auc, 0.10)),
        )
    return stats


if __name__ == "__main__":
    train, cal = dataset("train"), dataset("calibration")
    results = {}
    frozen = read("pim-frozen")
    for dro, alignment, key in [
        (False, False, "balanced"),
        (True, False, "dro"),
        (False, True, "alignment"),
        (True, True, "full"),
    ]:
        model = fit_encoder(train, cal, dro=dro, alignment=alignment)
        if key == "full":
            for name in ("layers", "head"):
                for a, b in zip(model[name], frozen[name], strict=True):
                    for left, right in zip(a, b, strict=True):
                        np.testing.assert_allclose(left, right, atol=1e-6)
        results[key] = describe(model, cal)
        print(key, results[key], flush=True)
    files = [Path("scripts/pim_ablation.py"), Path("scripts/pim_train.py"), REPORT / "pim-frozen.json"]
    save(
        REPORT / "pim-ablation.json",
        dict(results=results, sources={f.as_posix(): digest(f) for f in files}),
    )
