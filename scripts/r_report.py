"""Audit false peak counts and report paired changes in S precision."""

import json
import numpy as np
from scripts.r_evaluate import failures, pooled
from scripts.s_report import by_unit
from src.research import CFG, REPORT, save

NAMES = {"ltdb": "Long-term ECG", "mitdb": "Strict DS2", "svdb": "SVDB", "edb": "European ST-T"}


def read(name):
    return json.loads((REPORT / f"r-{name}.json").read_text())


def interval(delta):
    valid = delta[np.isfinite(delta)]
    return dict(valid=len(valid), interval=np.percentile(valid, [2.5, 97.5]) if len(valid) else None)


def paired(old, new):
    n = len(old)
    ids = np.random.default_rng(CFG["seed"]).integers(n, size=(CFG["bootstrap"], n))

    def scores(cms):
        cm = cms[ids].sum(1)
        tp = cm[:, 1, 1]
        estimates = []
        for den in (cm[:, :, 1].sum(1), cm[:, 1, :].sum(1)):
            estimates.append(np.divide(tp, den, out=np.full(len(tp), np.nan), where=den > 0))
        return np.stack(estimates)

    precision, recall = scores(new) - scores(old)
    return dict(
        S_precision=interval(precision),
        S_recall=interval(recall),
        full_f1_by_unit={k: by_unit(old, new, i) for i, k in enumerate("NSV")},
    )


def attribution(rows):
    """Where S calls come from, including a bound with perfect extra-peak removal."""
    matrices = np.asarray([u["base-S"]["full"] for u in rows.values()])
    s = matrices[:, :, 1]
    total = s.sum(axis=0)
    true = int(total[1])
    per_unit = s.sum(1) - s[:, 1]
    return dict(
        predicted_s_by_reference=dict(zip(("N", "S", "V", "F", "extra"), total, strict=True)),
        precision_if_remaining_extras_removed=true / int(total[:4].sum()) if total[:4].sum() else None,
        false_s_by_unit=dict(zip(rows, per_unit, strict=True)),
        largest_source=list(rows)[int(np.argmax(per_unit))],
    )


def audit(db):
    result = read(db)
    if result["freeze"] != read("frozen") or result["units"] != len(result["by_unit"]):
        raise ValueError("Inconsistent report")
    rows = list(result["by_unit"].values())
    output = {"attribution": attribution(result["by_unit"])}
    base = np.array([v["base-none"]["full"] for v in rows])
    for name, row in result["scores"].items():
        parent = name.split("-")[0] + "-none"
        values = {
            k: np.asarray([v[name][k] for v in rows]) for k in ("full", "matched", "removed", "detector")
        }
        before = np.array([v[parent]["full"] for v in rows])
        raw = np.array([v[parent]["detector"] for v in rows])
        det = values["detector"]
        after = values["full"]
        np.testing.assert_array_equal(after[:, :4].sum(2), base[:, :4].sum(2))
        np.testing.assert_array_equal(after[:, :4, :4], values["matched"])
        np.testing.assert_array_equal(raw[:, 0] + raw[:, 2], det[:, 0] + det[:, 2])
        np.testing.assert_array_equal(raw[:, :2].sum(1) - det[:, :2].sum(1), values["removed"].sum(1))
        if name.endswith("-S"):
            np.testing.assert_array_equal(before.sum(1)[:, [0, 2]], after.sum(1)[:, [0, 2]])
        totals = {k: v.sum(0) for k, v in values.items()}
        for k, v in pooled(totals).items():
            if k == "removed":
                np.testing.assert_array_equal(v, row[k])
            elif v != row[k]:
                raise ValueError(f"Inconsistent total for {db} {name} {k}")
        if name.endswith("-none"):
            continue
        for key, ref in (("production", "base-none"), ("parent", parent)):
            if failures(result["scores"][ref], row) != row["failed_vs_" + key]:
                raise ValueError("Decision mismatch")
        output[name] = dict(
            vs_production=paired(base, after),
            units_with_new_misses=int((det[:, 2] > raw[:, 2]).sum()),
            units_with_fewer_fp=int((det[:, 1] < raw[:, 1]).sum()),
        )
        if parent != "base-none":
            output[name]["vs_parent"] = paired(before, after)
    return output


def plot():
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11.6, 5.55))
    text, navy = "#425a71", "#132f48"
    fig.text(0.04, 0.90, "Confirming R peaks after classification", weight="bold", size=19, color=navy)
    fig.text(
        0.04,
        0.834,
        "Both policies use the production labels. Changes are measured against the same unfiltered predictions.",
        size=11,
        color=text,
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.174, right=0.925, bottom=0.24, top=0.712, wspace=0.31)
    for ax, title in zip(
        axes, ("False peaks removed (%)", "Full S precision gain (percentage points)"), strict=True
    ):
        ax.set_title(title, loc="left", weight="bold", size=11, pad=12, color=navy)
        ax.axhline(0.5, lw=1, color="#bccbd6")
        ax.set_yticks(range(4), list(NAMES.values()))
        ax.set_ylim(3.55, -0.55)
        ax.grid(axis="x", color="#e7edf1")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, colors=text)
        ax.spines[:].set_visible(False)
        ax.locator_params(axis="x", nbins=5)
        ax.margins(x=0.23)
    for i, db in enumerate(NAMES):
        r = read(db)["scores"]
        b = r["base-none"]
        for key, offset, color, title in (
            ("base-S", -0.17, "#00796f", "S calls only"),
            ("base-all", 0.17, "#325c9d", "All labels"),
        ):
            row = r[key]
            fp = 100 * (1 - row["detector"]["fp"] / b["detector"]["fp"])
            diff = 100 * (row["full"]["S_precision"] - b["full"]["S_precision"])
            star = " *" if row["failed_vs_production"] else ""
            for ax, v in zip(axes, (fp, diff), strict=True):
                ax.barh(i + offset, v, height=0.26, color=color, label=title if i == 0 else None)
                ax.annotate(
                    f"{v:.2f}" + star,
                    (v, i + offset),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    color=color,
                    size=9,
                )
    axes[0].legend(
        loc="upper left", bbox_to_anchor=(-0.48, -0.17), frameon=False, ncols=2, labelcolor=text
    )
    fig.text(
        0.445,
        0.098,
        "* At least one acceptance check failed, including any increase in misses.",
        color=text,
        size=9.5,
    )
    fig.text(
        0.04,
        0.039,
        "Long-term ECG was the new test. The other three benchmarks were previously examined. Full counts include extra and missed beats.",
        color=text,
        size=9.5,
    )
    fig.savefig(REPORT / "r-comparison.png", dpi=150)
    fig.clear()


if __name__ == "__main__":
    save(REPORT / "r-paired.json", {db: audit(db) for db in NAMES})
    plot()
