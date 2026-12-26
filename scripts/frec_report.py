"""Check patient-level matrices, referral preservation and paired N and F changes."""

import json
import numpy as np
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from scripts.vft_report import NAMES
from scripts.vfs_metrics import reviewed
from scripts.frec_metrics import update, measure, paired
from src.research import REPORT, save


def audit(db, cfg):
    prior = REPORT / f"vfs-{db}.json"
    if digest(prior) != cfg["cohorts"][db]:
        raise ValueError("Archived review changed")
    old = json.loads(prior.read_text())
    base = reviewed(np.asarray(old["reference_cm"]), np.asarray(old["models"]["review"]["by_unit"]))
    result = dict(reference=summary(base.sum(0)), units=len(old["keys"]), models={})
    for prefix, names, primary in (
        ("frec", cfg["variants"], cfg["primary"]),
        ("frec-combo", ["combined", "corroborated", "union"], "combined"),
    ):
        row = json.loads((REPORT / f"{prefix}-{db}.json").read_text())
        if (
            row["keys"] != old["keys"]
            or row["fs"] != old["fs"]
            or row["primary"] != primary
            or set(row["models"]) != set(names)
        ):
            raise ValueError("Changed evaluation")
        np.testing.assert_array_equal(base, row["reference_cm"])
        if result["reference"] != row["reference"]:
            raise ValueError("Inconsistent comparator")
        for name, value in row["models"].items():
            switches = np.asarray(value["by_unit"])
            if row["fs"] < 180 and name != "all_rates" and (switches.any() or value["ignored_Q"]):
                raise ValueError("Lower-rate decisions changed")
            after = update(base, switches)
            for a, b in zip(base, after, strict=True):
                for left, right in ((a, b), (a[:4, [0, 1, 2, 3, 4, 6]], b[:4, [0, 1, 2, 3, 4, 6]])):
                    prev, post = summary(left), summary(right)
                    if any(prev[k] != post[k] for k in "SV"):
                        raise ValueError("S or V changed")
                    if a[0, 0] == b[0, 0]:
                        for key in ("precision", "recall", "f1"):
                            v, w = prev["N"][key], post["N"][key]
                            if v is not None and w is not None and w < v:
                                raise ValueError("N regressed without lost N")
            metrics = measure(base.sum(0), switches.sum(0))
            for key, v in metrics.items():
                np.testing.assert_equal(v, value[key])
            delta = paired(base, switches)
            for k, metrics_by_class in delta.items():
                for key, test in metrics_by_class.items():
                    expected = value["paired"][k][key]
                    if expected["valid"] != test["valid"]:
                        raise ValueError("Changed bootstrap draws")
                    if test["valid"]:
                        np.testing.assert_allclose(test["interval"], expected["interval"])
            result["models"][name] = dict(
                **metrics,
                paired=delta,
                by_unit={k: v for k, v in zip(row["keys"], switches, strict=True) if v.any()},
            )
    return result


def chart(rows):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.5, 4.9), facecolor="white")
    navy = "#172d46"
    fig.text(
        0.05, 0.9, "Recovering fusion beats previously called N", fontsize=17, color=navy, weight="bold"
    )
    fig.text(
        0.05,
        0.815,
        "Green bars count F beats recovered. Orange bars count correct N calls lost.",
        fontsize=11,
        color=navy,
    )
    keys = ("recovery", "single", "strict", "combined")
    labels = ["Frozen multi-task", "Single task", "Strict multi-task", "Combination*"]
    for i, db in enumerate(["mitdb", "edb"]):
        ax = fig.add_axes([0.232 + i * 0.385, 0.265, 0.334, 0.426])
        ax.set_title(NAMES[db], color=navy, weight="bold", fontsize=11)
        ax.axvline(0, color="#90a0b0", lw=0.8)
        for j, k in enumerate(keys):
            r = rows[db]["models"][k]
            for sign, key, color in [(1, "recovered", "#007665"), (-1, "lost_N", "#b54a28")]:
                value = r[key]
                ax.barh(j, sign * value, height=0.43, color=color)
                ax.text(
                    sign * (value + 0.55),
                    j,
                    str(value),
                    color=color,
                    ha="left" if sign > 0 else "right",
                    va="center",
                    weight="bold" if value else "normal",
                )
        ax.set_xlim(-13, 25)
        ax.set_ylim(3.55, -0.55)
        ax.set_yticks(range(4), labels if i == 0 else [""] * 4)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=navy)
    fig.text(
        0.05,
        0.138,
        "*Exploratory. The combination recovered F beats from one patient per cohort, 213 and e0605.",
        fontsize=10,
        color=navy,
    )
    fig.text(
        0.05,
        0.07,
        "The three lower-rate cohorts retained all previous calls by design.",
        fontsize=10,
        color=navy,
    )
    fig.savefig(REPORT / "frec-comparison.png", dpi=135)


if __name__ == "__main__":
    cfg = json.loads((REPORT / "frec-frozen.json").read_text())
    rows = {db: audit(db, cfg) for db in NAMES}
    save(REPORT / "frec-summary.json", rows)
    chart(rows)
