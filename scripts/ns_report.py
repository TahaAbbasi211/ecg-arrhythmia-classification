"""Check archived N/S changes per unit and plot paired S precision differences."""

import json
import numpy as np
from scripts.ns_evaluate import assess, total
from scripts.r_report import NAMES
from src.research import REPORT, save


def read(name):
    return json.loads((REPORT / f"{name}.json").read_text())


def audit(keys, before, after):
    """List losses hidden by pooling. Ignore undefined patient metrics."""
    stats = assess(before, after)
    losses = {}
    for key, a, b in zip(keys, before, after, strict=True):
        if np.array_equal(a, b):
            continue
        old, new = total(a[None]), total(b[None])
        for mode in ("full", "matched"):
            for k, v in old[mode].items():
                if k.startswith("macro"):
                    continue
                new_v = new[mode][k]
                if v is not None and new_v is not None and new_v < v:
                    losses.setdefault(mode + "." + k, []).append(key)
    return dict(
        full=stats["full"],
        failed=stats["failed"],
        losses=losses,
        changes=stats["changed_by_truth"],
        improved_units=stats["improved_units"],
        paired=stats["paired"]["S_precision"],
    )


def report():
    nested = read("ns-nested")["by_patient"]
    before, after = [
        np.array([row[k]["full"] for row in nested.values()]) for k in ("reference", "candidate")
    ]
    np.testing.assert_array_equal(before.sum(0), read("ns-selection")["cm"]["full"])
    result = {"nested": dict(reference=total(before)["full"], consensus=audit(nested, before, after))}
    for db, row in read("ns-replay").items():
        units = read("r-" + db)["by_unit"]
        keys = row["groups"]
        before = np.array([units[k]["base-S"]["full"] for k in keys])
        np.testing.assert_array_equal(before.sum(0), row["reference"]["cm"])
        result[db] = dict(reference=total(before)["full"])
        for name, model in row["models"].items():
            changes = model["by_unit_nsvfq_extra"]
            if not set(changes) <= set(keys):
                raise ValueError("Unknown group")
            delta = np.array([changes.get(k, [0] * 6) for k in keys])[:, [0, 1, 2, 3, 5]]
            after = before.copy()
            after[:, :, 1] -= delta
            after[:, :, 0] += delta
            np.testing.assert_array_equal(after.sum(0), model["cm"])
            stats = audit(keys, before, after)
            if stats["failed"] != model["failed"] or stats["full"] != model["full"]:
                raise ValueError("Replay audit failed")
            result[db][name] = stats
    save(REPORT / "ns-summary.json", result)
    return result


def plot(result):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.4, 4.6), dpi=150)
    fig.subplots_adjust(left=0.20, bottom=0.22, right=0.965, top=0.76)
    ax = fig.subplots()
    for i, (db, row) in enumerate(result.items()):
        for name, step, color, label in [
            ("consensus", 0.14, "#1256a2", "Primary"),
            ("strict", -0.14, "#b64912", "Fixed conservative control"),
        ]:
            if name not in row:
                continue
            stats = row[name]
            delta = 100 * (stats["full"]["S_precision"] - row["reference"]["S_precision"])
            lo, hi = np.array(stats["paired"]["interval"]) * 100
            y = -i + step
            ax.hlines(y, lo, hi, color=color, lw=2)
            ax.scatter(delta, y, color=color, s=38, label=label if i == 1 else None, zorder=3)
    ax.set_yticks(-np.arange(len(result)), [NAMES.get(k, "Nested development") for k in result])
    ax.axvline(0, color="#758397", lw=1, zorder=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8f0")
    ax.set_ylim(-4.52, 0.62)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors="#23374a")
    fig.text(
        0.035,
        0.91,
        "Change in S precision after peak confirmation",
        fontsize=16,
        weight="bold",
        color="#152c42",
    )
    fig.text(
        0.035,
        0.835,
        "Percentage points with paired 95% bootstrap intervals by patient or record",
        fontsize=11,
        color="#3c5269",
    )
    fig.legend(loc="lower center", bbox_to_anchor=(0.52, 0.072), frameon=False, ncols=2)
    fig.text(
        0.035,
        0.036,
        "The primary rule lost true S beats in development, SVDB and European ST-T. Long-term N precision fell.",
        fontsize=9,
        color="#3c5269",
    )
    fig.savefig(REPORT / "ns-comparison.png")


if __name__ == "__main__":
    plot(report())
