"""Fixed-seed AP contrasts independent of N/S decision threshold search."""

import numpy as np
from sklearn.metrics import average_precision_score
from src.research import REPORT, RUN, save


def ablation():
    with np.load(RUN / "p-development.npz") as d:
        y = d["y"]
        subjects = d["subjects"][d["rec"]]
        folds = d["fold"]
    results = {}
    for name in ("qrs_rr", "cnn", "cnn_rr", "hybrid", "ds1_only", "rr_tree", "p_tree"):
        # Seed 42 for every architecture, including the first of the two hybrid runs.
        scores = np.load(RUN / f"p-{name}.npy")[0]
        results[name] = {}
        for source in ("mitdb", "incartdb"):
            subset = (y < 2) & np.char.startswith(subjects, source + "-")
            rows = []
            for fold in [None, 0, 1, 2, 3]:
                m = subset if fold is None else subset & (folds == fold)
                rows.append(
                    dict(
                        fold=fold,
                        n=int(m.sum()),
                        s=int(y[m].sum()),
                        ap=average_precision_score(y[m], scores[m]) if y[m].any() else None,
                    )
                )
            results[name][source] = rows
        print(name, *[round(values[0]["ap"], 4) for values in results[name].values()])
    save(REPORT / "p-ablation.json", results)


if __name__ == "__main__":
    ablation()
