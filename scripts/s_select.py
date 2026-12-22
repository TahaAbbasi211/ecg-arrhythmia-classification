"""Rank on DS1 only. One common setting must protect N and V in both CV designs."""

import numpy as np
from scripts.s_data import UNMATCHED
from scripts.s_study import development_data
from scripts.train_v3 import DS1
from src.metrics import matrix, metrics
from src.research import REPORT, RUN, save
from src.s_specialist import MODELS, EXTENDED, grouped_features, stability, revise

CANDIDATES = [(m,) for m in (*MODELS, *EXTENDED)] + [
    ("rr_small", "rr_extra"),
    ("rr_wide", "rr_extra"),
    ("rr_forest", "rr_extra"),
    ("extra", "boost"),
    ("rr_extra", "rr_boost"),
    ("forest", "rr_extra"),
    ("boost", "rr_boost", "extra", "rr_extra"),
    ("extra", "rr_extra"),
    ("forest", "rr_extra", "extra", "boost", "rr_boost"),
]
THRESHOLDS = np.arange(10, 100, 2) / 100


def counts(y, pred, missed):
    valid = y < 4
    matched = matrix(y[valid], pred[valid])
    full = np.pad(matched, ((0, 1), (0, 1)))
    full[:4, 4] = missed
    full[4, :3] = np.bincount(pred[y == UNMATCHED], minlength=3)
    return {"matched": matched, "full": full}


def summary(cms):
    result = {}
    for key, cm in cms.items():
        m = metrics(cm)
        result[key] = {
            label + "_" + k: m["classes"][label][k]
            for label in "NSV"
            for k in ("precision", "recall", "f1")
        }
        result[key]["macro_f1"] = m["macro_f1"]
    return result


def qualifies(before, after):
    for mode in ("matched", "full"):
        for result in (before, after):
            if any(
                result[mode][key] is None
                for key in (
                    "S_f1",
                    "S_recall",
                    "N_f1",
                    "N_recall",
                    "N_precision",
                    "V_f1",
                    "V_recall",
                    "V_precision",
                )
            ):
                return False
    return all(
        after[mode]["S_f1"] > before[mode]["S_f1"]
        and after[mode]["S_recall"] >= before[mode]["S_recall"]
        and all(
            after[mode][key] >= value
            for key, value in before[mode].items()
            if key.startswith(("N_", "V_"))
        )
        for mode in ("matched", "full")
    )


def study(data, outputs):
    y = data["dy"]
    missed = data["missed"].sum(0)

    def assess(pred):
        return summary(counts(y, pred, missed))

    reference = {k: assess(o["base"].astype(int)) for k, o in outputs.items()}
    ranked = []
    damp = grouped_features(data["dx"], data["dg"], stability)
    for names, adjust in [(names, adjust) for names in CANDIDATES for adjust in (True, False)]:
        scores = {
            k: (damp if adjust else 1.0) * np.mean([o[m] for m in names], axis=0)
            for k, o in outputs.items()
        }
        choices = []
        for t in THRESHOLDS:
            results = {k: assess(revise(o["base"], scores[k], t)) for k, o in outputs.items()}
            qualified = all(qualifies(reference[k], v) for k, v in results.items())
            values = [v["full"]["S_f1"] for v in results.values()]
            choices.append(
                dict(
                    models=names,
                    stability=adjust,
                    threshold=t,
                    qualified=qualified,
                    worst_s_f1=min(values),
                    mean_s_f1=np.mean(values),
                    results=results,
                )
            )
        ranked.append(max(choices, key=ranking))
    return dict(
        reference=reference,
        ranking=sorted(ranked, key=ranking, reverse=True),
        folds={
            k: [np.unique(data["dg"][o["fold"] == i]) for i in range(int(k))] for k, o in outputs.items()
        },
        training_records=DS1,
        thresholds=THRESHOLDS,
    )


def ranking(r):
    return r["qualified"], r["worst_s_f1"], r["mean_s_f1"], -len(r["models"])


if __name__ == "__main__":
    data = development_data()
    outputs = {str(n): dict(np.load(RUN / f"s-oof-{n}.npz")) for n in (4, 5)}
    for k, o in outputs.items():
        with np.load(RUN / f"s-extra-{k}.npz") as more:
            np.testing.assert_array_equal(o["fold"], more["fold"])
            o.update(more)
    report = study(data, outputs)
    save(REPORT / "s-development.json", report)
    for result in report["ranking"]:
        print(
            result["models"],
            result["stability"],
            result["threshold"],
            result["qualified"],
            result["worst_s_f1"],
        )
