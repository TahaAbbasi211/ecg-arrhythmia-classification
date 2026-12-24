"""Check patient-level totals, uncertainty and frozen decision constraints."""

import json
import numpy as np
from scripts.s_report import audit
from src.research import CFG, REPORT, save


def read(name):
    return json.loads((REPORT / f"p-{name}.json").read_text())


def paired_metrics(rows, mode):
    """Resample entire patients, including all their records, once per draw."""
    n = len(rows)
    ids = np.random.default_rng(CFG["seed"]).integers(n, size=(CFG["bootstrap"], n))
    values = []
    for kind in ("reference", "candidate"):
        cm = np.array([row[kind][mode] for row in rows.values()])[ids].sum(1)
        tp = cm.diagonal(axis1=1, axis2=2)[:, :3]
        values.append(
            {
                metric: np.divide(tp, denominator, where=denominator > 0, out=np.full(tp.shape, np.nan))
                for metric, denominator in (
                    ("precision", cm.sum(1)[:, :3]),
                    ("recall", cm.sum(2)[:, :3]),
                )
            }
        )
    return {
        label: {
            metric: np.nanpercentile(after[:, i] - values[0][metric][:, i], [2.5, 97.5])
            for metric, after in values[1].items()
        }
        for i, label in enumerate("NSV")
    }


def assess(report):
    result = audit(report)
    rows = report["by_patient"]
    if report["patients"] != len(rows):
        raise ValueError("Invalid subject count")
    failed = []
    for mode in ("matched", "full"):
        intervals = paired_metrics(rows, mode)
        for label in "NSV":
            ref, new = [report[mode][kind]["classes"][label] for kind in ("reference", "candidate")]
            result[mode][label]["intervals_95"] = intervals[label]
            result[mode][label]["precision_delta"] = new["precision"] - ref["precision"]
            for metric in ("precision", "recall", "f1"):
                if label == "S" and metric == "precision":
                    continue
                strict = label == "S" and metric == "f1"
                if new[metric] < ref[metric] or (strict and new[metric] == ref[metric]):
                    failed.append(f"{mode}.{label}_{metric}")
    if bool(failed) == report["passed"]:
        raise ValueError("Unexpected qualification status")
    result["failed"] = failed
    result["unmatched_n_change"] = {
        key: v["candidate"]["full"][4][0] - v["reference"]["full"][4][0] for key, v in rows.items()
    }
    return result


def compare():
    primary = read("edb")
    mapping = primary["record_to_patient"]
    if (
        len(mapping) != 90
        or set(mapping.values()) != set(primary["by_patient"])
        or primary["patients"] != 79
        or set(primary["channels"]) != set(mapping)
    ):
        raise ValueError("Incomplete external test")
    if primary["freeze"] != read("frozen"):
        raise ValueError("Test does not match the frozen model")
    reports = {"oof": read("oof"), "edb": primary}
    selection = read("selection")
    if len(reports["oof"]["by_patient"]) != 54 or primary["freeze"]["name"] != selection["chosen"]:
        raise ValueError("Development mismatch")
    for model in ("rr_tree", "p_tree"):
        row = read(f"edb-{model}")
        chosen = selection["models"][model]
        if (
            row["name"] != model
            or row["setting"] != chosen["best"]["setting"]
            or row["qrs_floor"] != chosen["qrs_floor"]
        ):
            raise ValueError("Unexpected control model")
        if row["by_patient"].keys() != primary["by_patient"].keys():
            raise ValueError("Unpaired patients")
        for key, patient in row["by_patient"].items():
            if patient["reference"] != primary["by_patient"][key]["reference"]:
                raise ValueError(f"Different baseline for {key}")
        reports[model] = row
    return {key: assess(value) for key, value in reports.items()}


def plot(results):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11.2, 5.4), facecolor="white")
    navy, text, line = "#132e48", "#415b70", "#dae3e9"
    fig.text(0.04, 0.90, "Class S gains and the cost in N precision", weight="bold", size=19, color=navy)
    fig.text(
        0.04,
        0.839,
        "Change from the paired baseline in percentage points  /  95% patient bootstrap intervals",
        size=11,
        color=text,
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.244, right=0.97, top=0.72, bottom=0.22, wspace=0.31)
    names = ["Development · CNN + RR", "EDB · CNN + RR", "EDB · RR trees", "EDB · RR + shape trees"]
    for ax, label, title in zip(axes, ("S", "N"), ("S F1", "N precision"), strict=True):
        ax.set_title(title, loc="left", weight="bold", color=navy, pad=12)
        ax.axvline(0, color=text, lw=1, ls="--")
        ax.axhline(0.5, color=line)
        ax.set_yticks(range(4), names)
        ax.set_ylim(3.55, -0.55)
        for i, study in enumerate(results.values()):
            point = study["full"][label]
            if label == "S":
                value = point["delta"]
                bounds = point["interval"]
            else:
                value = point["precision_delta"]
                bounds = point["intervals_95"]["precision"]
            color = "#006c68" if value >= 0 else "#bd452f"
            ax.plot(np.asarray(bounds) * 100, [i, i], color=color, lw=2.3, solid_capstyle="round")
            ax.scatter(100 * value, i, s=68, color=color, zorder=3, edgecolors="white")
            ax.annotate(
                f"{100 * value:+.3f}",
                (100 * value, i),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                size=9,
                color=color,
                weight="bold",
            )
        ax.tick_params(axis="both", length=0, pad=7, colors=text)
        ax.grid(axis="x", color="#eef2f6")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.locator_params(axis="x", nbins=5)
        ax.margins(x=0.12)
    fig.text(
        0.04,
        0.087,
        "Full counts include missed beats and extra detections. All V predictions stayed fixed. Axis scales differ.",
        size=10,
        color=text,
    )
    fig.text(
        0.04,
        0.043,
        "Model selection used 54 development patients. EDB includes 79 separate test patients. Tree models are secondary controls.",
        size=10,
        color=text,
    )
    fig.savefig(REPORT / "p-comparison.png", dpi=150)
    fig.clear()


def plot_ablation():
    """Show fold variation without averaging AP across groups of different sizes."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    rows = read("ablation")
    fig = Figure(figsize=(10.5, 5.2))
    navy, text, base, extra = "#132e48", "#415b70", "#a95021", "#006c68"
    fig.text(0.04, 0.90, "What did the pre-QRS channels add?", size=19, weight="bold", color=navy)
    fig.text(
        0.04,
        0.84,
        "S average precision on matched N and S beats in patient-held-out development folds",
        color=text,
        size=11,
    )
    pairs = [("qrs_rr", base, "QRS + RR"), ("cnn_rr", extra, "Pre-QRS + QRS + RR")]
    fig.legend(
        handles=[
            Line2D([], [], marker="o", color=color, lw=0, label=label) for _, color, label in pairs
        ],
        loc="upper right",
        bbox_to_anchor=(0.975, 0.965),
        ncols=2,
        frameon=False,
        labelcolor=text,
        handletextpad=0.1,
        columnspacing=1.1,
    )
    fig.subplots_adjust(left=0.105, right=0.965, top=0.72, bottom=0.20, wspace=0.16)
    for ax, source, title in zip(
        fig.subplots(1, 2, sharey=True), ("mitdb", "incartdb"), ("MIT-BIH DS1", "INCART"), strict=True
    ):
        ax.set_title(title, loc="left", weight="bold", color=navy, pad=12)
        ax.axhspan(-0.5, 0.5, color="#eef4f7")
        ax.set_yticks(range(5), ["Pooled", "Fold 1", "Fold 2", "Fold 3", "Fold 4"])
        ax.set_ylim(4.5, -0.5)
        ax.set_xlim(0, 1)
        for i in range(5):
            a, b = [rows[name][source][i]["ap"] for name, _, _ in pairs]
            ax.plot([a, b], [i + 0.10, i - 0.10], lw=1.5, color="#9baebc")
            for v, offset, color in [(a, 0.10, base), (b, -0.10, extra)]:
                ax.scatter(v, i + offset, color=color, edgecolor="white", s=74, zorder=3)
            if i == 0:
                ax.text(
                    a - 0.04, i + 0.17, f"{a:.3f}", ha="right", va="center", weight="bold", color=base
                )
                ax.text(
                    b + 0.04, i - 0.12, f"{b:.3f}", ha="left", va="center", weight="bold", color=extra
                )
        ax.tick_params(length=0, pad=7, colors=text)
        ax.grid(axis="x", color="#e4eaee")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.text(
        0.04,
        0.064,
        "Both models use seed 42. The pooled score ranks all held-out beats together. The channels cover the expected P region.",
        size=10,
        color=text,
    )
    fig.savefig(REPORT / "p-ablation.png", dpi=150)
    fig.clear()


if __name__ == "__main__":
    results = compare()
    save(REPORT / "p-paired.json", results)
    plot(results)
    plot_ablation()
