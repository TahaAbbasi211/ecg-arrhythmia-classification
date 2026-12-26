"""Audit all saved patient matrices and summarize the fixed V/F comparison."""

import json
import numpy as np

from scripts.vft_metrics import comparison, summary, verify
from src.research import REPORT, save

NAMES = dict(
    mitdb="Strict DS2", edb="European ST-T", svdb="SVDB", ltdb="Long-term ECG", ltafdb="Long Term AF"
)


def audit(data):
    keys = data["keys"]
    old = np.asarray(data["reference_cm"])
    if old.shape != (len(keys), 6, 6) or len(set(keys)) != len(keys):
        raise ValueError("Invalid unit list")
    base = summary(old.sum(0))
    if base != data["reference"]:
        raise ValueError("Inconsistent baseline")
    result = dict(units=len(keys), reference=base, models={})
    for name, row in data["models"].items():
        diff = np.asarray(row["delta_V_by_unit"])
        if diff.shape != old.shape[:2]:
            raise ValueError("Invalid patient changes")
        new = old.copy()
        new[:, :, 2] += diff
        new[:, :, 3] -= diff
        verify(old, new)
        np.testing.assert_array_equal(new.sum(0), row["cm"])
        stats = comparison(old.sum(0), new.sum(0))
        if any(row[k] != v for k, v in stats.items()):
            raise ValueError("Inconsistent pooled comparison")
        delta = diff[:, 3] - diff[:, 2]
        for direction, mask in (("improved", delta < 0), ("worse", delta > 0)):
            if np.asarray(keys)[mask].tolist() != row["paired"][direction]:
                raise ValueError("Inconsistent unit results")
        for a, b in zip(old, new, strict=True):
            for x, y in ((a, b), (a[:4, :5], b[:4, :5])):
                before, after = summary(x), summary(y)
                if any(before[k] != after[k] for k in "NS"):
                    raise ValueError("N or S changed")
        result["models"][name] = dict(
            confusions=stats["confusions"],
            delta=stats["delta"],
            improved=int((delta < 0).sum()),
            worse=int((delta > 0).sum()),
            unchanged=int((delta == 0).sum()),
            delta_interval=row["paired"]["delta"]["interval"],
            delta_by_unit={k: int(d) for k, d in zip(keys, delta, strict=True) if d},
        )
    primary = data["models"][data["primary"]]
    result["primary"] = {k: primary[k] for k in base}
    return result


def chart(results):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.8, 4.8), facecolor="white")
    ax = fig.add_axes([0.19, 0.25, 0.52, 0.52])
    navy = "#172d46"
    controls = results["ltafdb"]
    labels = [controls[k]["F"]["predicted"] for k in ("reference", "primary")]
    positive = [row for row in results.values() if row["reference"]["F"]["support"]]
    better = sum(r["primary"]["confusions"] < r["reference"]["confusions"] for r in positive)
    fig.text(
        0.035,
        0.90,
        f"V and F errors fell on {better} of {len(positive)} cohorts with fusion beats",
        color=navy,
        weight="bold",
        fontsize=16,
    )
    fig.text(
        0.035,
        0.82,
        "Change in combined V / F errors relative to the five-class baseline. Lower is better.",
        color="#475d73",
        fontsize=11,
    )
    fig.text(0.765, 0.79, "Baseline", color=navy, weight="bold")
    fig.text(0.892, 0.79, "Hybrid", color=navy, weight="bold")
    ax.set_xlim(-40, 85)
    ax.set_ylim(-0.5, len(NAMES) - 0.5)
    ax.axvline(0, color=navy, lw=1)
    ax.set_yticks(range(len(NAMES)), [*list(NAMES.values())[:-1], "Long Term AF *"])
    for i, db in enumerate(NAMES):
        a, b = [results[db][k]["confusions"] for k in ("reference", "primary")]
        change = 100 * (b - a) / a
        color = "#087665" if change < 0 else "#bc4725"
        ax.barh(i, change, height=0.49, color=color)
        ax.text(
            change + (2 if change >= 0 else -2),
            i,
            f"{change:+.1f}%",
            color=color,
            ha="left" if change >= 0 else "right",
            va="center",
            weight="bold",
        )
        for xpos, value in ((1.16, a), (1.39, b)):
            ax.text(
                xpos,
                i,
                f"{value:,}",
                va="center",
                ha="right",
                transform=ax.get_yaxis_transform(),
                fontsize=11,
                color=navy,
            )
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=navy)
    ax.set_xticks([-20, 0, 20, 40, 60, 80], ["−20%", "0", "+20%", "+40%", "+60%", "+80%"])
    fig.text(
        0.035,
        0.105,
        f"* No F references. Only V labeled F contributes here. Total false F calls were {labels[0]} at baseline and {labels[1]} with the hybrid.",
        color="#475d73",
        fontsize=10,
    )
    fig.text(
        0.035,
        0.045,
        "Retrospective replay   /   N and S decisions unchanged   /   Point estimates only",
        color="#475d73",
        fontsize=9,
    )
    fig.savefig(REPORT / "vft-comparison.png", dpi=145)


def main():
    freeze = json.loads((REPORT / "vft-frozen.json").read_text())
    if set(freeze["retrospective"]) != set(NAMES):
        raise ValueError("Cohort mismatch")
    results = {}
    for db in NAMES:
        data = json.loads((REPORT / f"vft-{db}.json").read_text())
        if data["primary"] != freeze["primary"]:
            raise ValueError("Incorrect primary model")
        results[db] = audit(data)
        print(db, results[db]["models"][freeze["primary"]])
    save(REPORT / "vft-summary.json", results)
    chart(results)


if __name__ == "__main__":
    main()
