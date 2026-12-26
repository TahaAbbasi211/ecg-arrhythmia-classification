"""Pick multirate limits from development-only scores and freeze replay."""

import hashlib
from itertools import product
import json
import numpy as np
from sklearn.metrics import average_precision_score
from scripts.vfm_train import development_inputs
from scripts.verify_assets import digest
from scripts.vft_metrics import comparison, matrix, summary
from src.research import REPORT, RUN, save
from src.vf_moe import route
from src.vft_decision import blend
from src.vfr_policy import variants

NAMES = ("full", "replicate", "plain", "single")
LOWS = (0, 0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3)
HIGHS = (0.9, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9999, 1)
WEIGHTS = (0, 0.5, 1.0)


def select(vf, y, scenarios):
    options = []
    for alpha in WEIGHTS:
        tasks = []
        for previous, scores, cm in scenarios:
            # One operating point must work with both training seeds and every input view.
            a, b = [blend(scores[k], vf, alpha) for k in ("full", "replicate")]

            def counts(mask):
                row = np.bincount(y[mask], minlength=6)
                row[4] = 0
                return row

            demote = {v: counts((previous == 3) & (np.maximum(a, b) <= v) & (v > 0)) for v in LOWS}
            promote = {v: counts((previous == 2) & (np.minimum(a, b) >= v) & (v < 1)) for v in HIGHS}
            tasks.append((demote, promote, cm, summary(cm)))
        for low, high in product(LOWS, HIGHS):
            gains = []
            for demote, promote, old, ref in tasks:
                delta = demote[low] - promote[high]
                if delta[2] < 0 or delta[3] > 0:
                    break
                new = old.copy()
                new[:, 2] += delta
                new[:, 3] -= delta
                metrics = summary(new)
                if any(metrics[k]["f1"] < ref[k]["f1"] for k in "VF"):
                    break
                gains.append(ref["confusions"] - metrics["confusions"])
            if len(gains) == len(tasks):
                options.append((min(gains), sum(gains), high - low, alpha, (low, high, alpha)))
    if not options:
        raise ValueError("Missing unchanged rule")
    return max(options)[-1], len(options)


def main():
    d, vf, use, block, rules, _ = development_inputs()
    gate = json.loads((REPORT / "vfm-frozen.json").read_text())
    if rules != gate["rules"]:
        raise ValueError("Mixture changed")
    scores = {}
    ap = {}
    expected = use | np.isin(d["y"], [2, 3])
    for name in NAMES:
        with np.load(RUN / f"vfr-{name}.npz") as f:
            np.testing.assert_array_equal(expected, f["use"])
            raw = f["scores"]
        valid = np.isin(d["y"][expected], [2, 3])
        ap[name] = [average_precision_score(d["y"][expected][valid] == 3, p[valid]) for p in raw.T]
        scores[name] = raw[use[expected]]
    y = d["y"]
    missed = d["missed"].sum(0)
    tasks = []
    rates = json.loads((REPORT / "vfr-full.json").read_text())["rates"]
    for j, rate in enumerate(rates):
        previous = vf.argmax(1)
        previous[use] = route(block, rate, gate)[0]["moe"]
        cm = matrix(y, previous, missed)
        tasks.append((previous[use], {k: v[:, j] for k, v in scores.items()}, cm))
    rule, n = select(vf[use], y[use], tasks)
    print("Selected", rule, n, flush=True)
    results = {}
    for rate, (base, values, old) in zip(rates, tasks, strict=True):
        candidates = variants(base, vf[use], values, rule)
        report = {}
        for name, value in candidates.items():
            p = vf.argmax(1)
            p[use] = value
            report[name] = comparison(old, matrix(y, p, missed))
        results[rate] = dict(previous=summary(old), models=report)
        print(
            rate, summary(old)["confusions"], {k: v["confusions"] for k, v in report.items()}, flush=True
        )
    prior = json.loads((REPORT / "vfm-development.json").read_text())["pooled"]["models"]["moe"]
    if any(v != prior[k] for k, v in results[360]["previous"].items()):
        raise ValueError("Unchanged mixture mismatch")
    save(REPORT / "vfr-development.json", dict(rates=rates, AP=ap, scenarios=results))
    save(
        REPORT / "vfr-frozen.json",
        dict(
            primary="multirate",
            rule=rule,
            eligible=n,
            variants=list(candidates),
            low_grid=LOWS,
            high_grid=HIGHS,
            parent=digest(REPORT / "vfm-frozen.json"),
            checkpoints={
                k: hashlib.sha256((RUN / f"vfr-{k}.pt").read_bytes()).hexdigest() for k in NAMES
            },
            cohorts={db: digest(REPORT / f"vfm-{db}.json") for db in gate["cohorts"]},
        ),
    )


if __name__ == "__main__":
    main()
