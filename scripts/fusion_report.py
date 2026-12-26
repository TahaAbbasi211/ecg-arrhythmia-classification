"""Reconcile per-unit counts and bootstrap the change in F review F1."""

import json
import numpy as np
from scripts.r_report import NAMES, interval
from src.research import CFG, REPORT, save


def paired(rows):
    n = len(rows)
    draws = np.random.default_rng(CFG["seed"]).integers(n, size=(CFG["bootstrap"], n))

    def f1(which):
        table = np.array(
            [[unit[which][field] for field in ("true", "flagged", "support")] for unit in rows]
        )
        tp, flags, support = table[draws].sum(1).T
        # The metric comparison is undefined on resamples without F references.
        return np.divide(2 * tp, flags + support, out=np.full(len(tp), np.nan), where=support > 0)

    return interval(f1("primary") - f1("previous"))


def audit(db):
    result = json.loads((REPORT / f"fusion-{db}.json").read_text())
    groups = list(result["groups"].values())
    old = result["pooled"]["previous"]
    candidate = result["pooled"][result["primary"]]
    for name, model in [("primary", candidate), ("previous", old)]:
        for field in ("true", "flagged", "support", "by_truth"):
            np.testing.assert_array_equal(
                np.array([g[name][field] for g in groups]).sum(0), model[field]
            )
    guard = result["S_vs_guard"]
    extra = guard["policies"]["screened"]
    previous = guard["reference"]
    for mode in ("full", "matched"):
        for metric in ("precision", "recall", "f1"):
            k = "V_" + metric
            if previous[mode][k] != extra[mode][k]:
                raise ValueError("V metric changed")
    positives = [k for k, g in result["groups"].items() if g["primary"]["support"]]
    return dict(
        units=len(groups),
        positive_units=positives,
        old=old,
        primary=candidate,
        f1_by_model={k: v["f1"] for k, v in result["pooled"].items()},
        paired_f1=paired(groups),
        S_reference=previous["full"],
        S_candidate=extra["full"],
        S_interval=extra["paired"],
        extra_changes=extra["changes_nsvfqx"],
        failed=extra["failed"],
        losses=extra["losses"],
        S_passed=extra["passed"],
        control=guard["policies"]["unscreened"]["changes_nsvfqx"],
    )


def plot(summary):
    from matplotlib.figure import Figure

    data = [(k, v) for k, v in summary.items() if v["primary"]["support"]]
    fig = Figure(figsize=(10.2, 4.9), dpi=140)
    fig.subplots_adjust(left=0.16, bottom=0.22, right=0.965, top=0.75, wspace=0.50)
    a, b = fig.subplots(1, 2)
    for i, (name, model, color) in enumerate(
        [
            ("Five-class", "previous", "#728197"),
            ("QRS", "qrs", "#b9631c"),
            ("Mined", "mined", "#6257a7"),
            ("Combined", "combined", "#08776b"),
        ]
    ):
        values = [100 * r["f1_by_model"][model] for _, r in data]
        a.barh(-np.arange(len(data)) + 0.3 - i * 0.2, values, height=0.16, color=color, label=name)
    a.set_yticks(-np.arange(len(data)), [NAMES[k] for k, _ in data])
    a.set_title("Fusion review F1 (%)", fontsize=11, loc="left", weight="bold", pad=10)
    b.set_title("S precision gain (percentage points)", fontsize=11, loc="left", weight="bold", pad=10)
    for j, (db, row) in enumerate(summary.items()):
        low, high = 100 * np.array(row["S_interval"]["interval"])
        value = 100 * (row["S_candidate"]["S_precision"] - row["S_reference"]["S_precision"])
        b.hlines(-j, low, high, color="#08776b", lw=2)
        b.scatter(value, -j, color="#08776b", s=36, zorder=3)
    b.set_yticks(-np.arange(len(summary)), [NAMES.get(k, "Long Term AF") for k in summary])
    b.axvline(0, color="#728197", lw=1)
    b.set_ylim(-4.5, 0.5)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8f0")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#23354f", labelsize=9)
    fig.text(
        0.028,
        0.899,
        "Fusion review and additional S corrections",
        fontsize=16,
        weight="bold",
        color="#172d47",
    )
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.072), frameon=False, ncols=4)
    fig.text(
        0.028,
        0.042,
        "Long Term AF has no F references. S gains use the previous cautious rule and paired 95% bootstrap intervals.",
        fontsize=9,
        color="#455870",
    )
    fig.savefig(REPORT / "fusion-comparison.png")


if __name__ == "__main__":
    freeze = json.loads((REPORT / "fusion-frozen.json").read_text())
    summary = {db: audit(db) for db in freeze["retrospective"]}
    save(REPORT / "fusion-summary.json", summary)
    plot(summary)
