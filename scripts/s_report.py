"""Audit pooled results against patient matrices and plot paired uncertainty."""

import json
import numpy as np
from src.metrics import metrics
from src.research import REPORT, save
from scripts.s_select import summary, qualifies

STUDIES = {
    "B": "Full replacement · DS2",
    "D": "Full replacement · SVDB",
    "nested": "Nested bounds · DS1",
    "10s": "10 s clips · DS1",
    "60s": "60 s clips · DS1",
    "300s": "300 s clips · DS1",
    "lopo-65": "Leave one out · 65 rounds",
    "lopo-100": "Leave one out · 100 rounds",
    "incart": "Primary bounds · INCART",
    "incart-robust": "Secondary bounds · INCART",
}


def by_unit(reference, candidate, label):
    """Unweighted average over subjects with positive references, including zero F1."""
    values = []
    for a, b in zip(reference, candidate, strict=True):
        if a[label].sum():
            values.append([2.0 * m[label, label] / (m[label].sum() + m[:, label].sum()) for m in (a, b)])
    if not values:
        return dict(units=0)
    before, after = np.asarray(values).T
    return dict(
        units=len(before),
        mean_before=before.mean(),
        mean_after=after.mean(),
        improved=(after > before).sum(),
        unchanged=(after == before).sum(),
        worse=(after < before).sum(),
    )


def audit(result):
    rows = result.get("by_record", result.get("by_patient"))
    totals = {"reference": {}, "candidate": {}}
    output = {}
    for mode in ("matched", "full"):
        a, b = [np.array([row[kind][mode] for row in rows.values()]) for kind in totals]
        np.testing.assert_array_equal(a.sum(axis=2), b.sum(axis=2))
        np.testing.assert_array_equal(a[:, :, 2:], b[:, :, 2:])
        output[mode] = {}
        for kind, cms in zip(totals, (a, b), strict=True):
            pooled = cms.sum(axis=0)
            np.testing.assert_array_equal(result[mode][kind]["cm"], pooled)
            recomputed = metrics(pooled)
            for label in "NSV":
                for metric in ("precision", "recall", "f1"):
                    if (
                        recomputed["classes"][label][metric]
                        != result[mode][kind]["classes"][label][metric]
                    ):
                        raise ValueError(f"Stale {mode} {label} {metric}")
            totals[kind][mode] = pooled
        for i, k in enumerate("NSV"):
            delta = (
                result[mode]["candidate"]["classes"][k]["f1"]
                - result[mode]["reference"]["classes"][k]["f1"]
            )
            output[mode][k] = dict(
                delta=delta,
                interval=result[mode]["delta_f1_95"][k]["interval"],
                by_unit=by_unit(a, b, i),
            )
    if qualifies(summary(totals["reference"]), summary(totals["candidate"])) != result["passed"]:
        raise ValueError("Inconsistent gate status")
    return output


def plot(results):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11.4, 6.6))
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.245, right=0.965, top=0.81, bottom=0.18, wspace=0.27)
    fig.text(
        0.045,
        0.925,
        "Does the S gain hold across patients?",
        fontsize=19,
        weight="bold",
        color="#143451",
    )
    fig.text(
        0.045,
        0.875,
        "Change in matched F1 from the corresponding HGB baseline",
        fontsize=12,
        color="#38546b",
    )
    for ax, k in zip(axes, ("S", "N"), strict=True):
        ax.set_title(f"Class {k}", fontsize=12, weight="bold", loc="left", color="#143451")
        ax.axvline(0, color="#7b8691", lw=1, ls="--")
        ax.set_yticks(range(len(STUDIES)), STUDIES.values())
        ax.set_ylim(len(STUDIES) - 0.45, -0.55)
        for i, line in enumerate(results.values()):
            point = line["matched"][k]
            color = "#006c68" if point["delta"] >= 0 else "#bd452f"
            lo, hi = point["interval"]
            ax.plot([lo, hi], [i, i], color=color, lw=2, solid_capstyle="round")
            ax.scatter(point["delta"], i, s=55, color=color, zorder=3, edgecolors="white")
        for y in (1.5, 7.5):
            ax.axhline(y, color="#cfdae2", lw=0.8)
        ax.tick_params(axis="both", length=0, pad=6, colors="#354e63")
        ax.grid(axis="x", color="#e8eef3")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.locator_params(axis="x", nbins=5)
        ax.margins(x=0.08)
    fig.text(
        0.045,
        0.073,
        "Lines show 95% paired bootstrap intervals over patients, or records for SVDB. All V labels stayed fixed.",
        fontsize=10,
        color="#38546b",
    )
    fig.text(
        0.045,
        0.038,
        "DS1 results share development subjects. Each panel uses a separate scale. The points show pooled estimates.",
        fontsize=10,
        color="#38546b",
    )
    fig.savefig(REPORT / "s-comparison.png", dpi=150)
    fig.clear()


if __name__ == "__main__":
    results = {name: audit(json.loads((REPORT / f"s-{name}.json").read_text())) for name in STUDIES}
    save(REPORT / "s-paired.json", results)
    plot(results)
