"""Remove 208 from fitting the new encoders. Keep all parent scores and thresholds fixed."""

import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from scripts.mlf_train import prepare, CONFIG
from scripts.mlf_freeze import development, counts, report
from src.multilead import train, predict, restore
from src.mlf_policy import decisions
from src.research import REPORT, save


def main(equal_f=False):
    d, args = development()
    w, x = prepare(d)
    patient = d["id"]
    y = d["y"]
    removed = np.unique(patient[d["subjects"][d["rec"]] == "mitdb-208"])
    if len(removed) != 1:
        raise ValueError("Invalid patient mapping")
    keep = ~np.isin(patient, removed)
    cfg = json.loads((REPORT / "mlf-frozen.json").read_text())
    reference = json.loads((REPORT / "mlf-development.json").read_text())["without_208"]
    scores = args[-1]
    folds = []
    for part in range(4):
        test = (d["fold"] == part) & keep
        tr = (d["fold"] != part) & keep & (y != 4)
        if set(patient[tr]) & set(patient[test]):
            raise ValueError("Patient leakage")
        reuse = bool((d["fold"][~keep] == part).all())
        row = dict(
            fold=part,
            train=np.unique(patient[tr]),
            test=np.unique(patient[test]),
            reuse=reuse and not equal_f,
        )
        if not reuse or equal_f:
            for name in scores:
                if equal_f and name == "mono":
                    continue
                state = train(w[tr], x[tr], y[tr], patient[tr], equal_f=equal_f, **CONFIG[name])
                scores[name][test] = predict(restore(state), state, w[test], x[test])
                print(part, name, flush=True)
        folds.append(row)
    changes, _ = decisions(*args, cfg["rule"], 360, d["rec"])
    if equal_f:
        del changes["mono"]
    units = reference["keys"]
    switch = {k: np.stack([counts(y, (patient == u) & v) for u in units]) for k, v in changes.items()}
    result = report(units, np.array(reference["reference_cm"]), switch)
    path = "mlf-equal.json" if equal_f else "mlf-sensitivity.json"
    save(REPORT / path, dict(removed=removed, folds=folds, result=result))
    print(result["models"]["fusion"]["by_truth"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--equal-f", action="store_true")
        main(parser.parse_args().equal_f)
