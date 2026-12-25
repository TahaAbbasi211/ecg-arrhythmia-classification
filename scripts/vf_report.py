"""Check the frozen primary policy against confirmation and raw deployment counts."""

import json
import numpy as np
from scripts.ns_evaluate import failures, total
from scripts.r_report import NAMES
from src.research import REPORT, save


def read(name):
    return json.loads((REPORT / f"{name}.json").read_text())


def raw_losses(keys, raw, after):
    losses = {}
    for key, a, b in zip(keys, raw, after, strict=True):
        if np.array_equal(a, b):
            continue
        old, new = total(a[None]), total(b[None])
        for mode in ("full", "matched"):
            for name, v in old[mode].items():
                w = new[mode][name]
                if name.startswith(("N_", "S_", "V_")) and v is not None and w is not None and w < v:
                    losses.setdefault(mode + "." + name, []).append(key)
    return losses


def summarize(db, primary):
    r = read("vf-" + db)
    if r["primary"] != primary:
        raise ValueError("Changed primary policy")
    keys = r["keys"]
    if "production_by_record" in r:
        raw, before = (np.array(r[k]) for k in ("production_by_record", "before_by_record"))
    else:
        source = read("r-" + db)["by_unit"]
        raw, before = (
            np.array([source[key][k]["full"] for key in keys]) for k in ("base-none", "base-S")
        )
    np.testing.assert_array_equal(raw.sum(0), r["production"]["cm"])
    np.testing.assert_array_equal(before.sum(0), r["reference"]["cm"])
    result = r["policies"][primary]
    previous = r["policies"]["previous"]

    def delta(row):
        return np.array([row["by_unit"].get(k, [0] * 6) for k in keys])

    blocked = delta(previous) - delta(result)
    if np.any(blocked < 0):
        raise ValueError("New corrections outside the proposal set")
    selected = delta(result)[:, [0, 1, 2, 3, 5]]
    after = before.copy()
    after[:, :, 1] -= selected
    after[:, :, 0] += selected
    np.testing.assert_array_equal(after.sum(0), result["cm"])
    np.testing.assert_array_equal(after[:, :, 2], before[:, :, 2])
    return dict(
        units=len(keys),
        changed_units=int((selected.sum(1) > 0).sum()),
        raw=r["production"]["full"],
        confirmed=r["reference"]["full"],
        screened=result["full"],
        delta_interval=result["paired"]["interval"],
        corrected_by_truth=result["changes_nsvfqx"],
        blocked_by_truth=blocked.sum(0),
        vs_raw_failed=failures(total(raw), total(after)),
        vs_raw_unit_losses=raw_losses(keys, raw, after),
        vs_confirmed_failed=result["failed"],
        vs_confirmed_unit_losses=result["losses"],
        passed=result["passed"],
    )


def plot(rows):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.2, 4.35), dpi=140)
    fig.subplots_adjust(left=0.18, bottom=0.18, right=0.69, top=0.75)
    ax = fig.subplots()
    for i, (db, row) in enumerate(rows.items()):
        a, b = [row[k]["S_precision"] * 100 for k in ("confirmed", "screened")]
        low, high = np.array(row["delta_interval"]) * 100
        color = "#126660" if row["passed"] else "#995018"
        ax.hlines(-i, low, high, color=color, lw=2.5)
        ax.scatter(b - a, -i, color=color, s=48, zorder=3)
        ax.text(
            1.05,
            -i,
            f"{a:.3f}%   →   {b:.3f}%",
            transform=ax.get_yaxis_transform(),
            va="center",
            color="#23354f",
            fontsize=10,
        )
        ax.text(
            1.52,
            -i,
            f"{row['corrected_by_truth'][0]:,}",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="right",
            color="#23354f",
            fontsize=10,
        )
    ax.set_yticks(-np.arange(len(rows)), [NAMES.get(k, "Long Term AF") for k in rows])
    ax.axvline(0, color="#718096", lw=1, zorder=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8f0")
    ax.set_ylim(-4.5, 0.5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors="#23354f")
    fig.text(
        0.028,
        0.90,
        "S precision after multiclass screening",
        fontsize=16,
        weight="bold",
        color="#172d47",
    )
    fig.text(
        0.028,
        0.812,
        "Change from peak confirmation in percentage points with paired 95% intervals",
        fontsize=10,
        color="#455870",
    )
    fig.text(0.713, 0.812, "Before and after", fontsize=10, weight="bold", color="#172d47")
    fig.text(0.956, 0.812, "N fixed", ha="right", fontsize=10, weight="bold", color="#172d47")
    fig.text(
        0.028,
        0.045,
        "Long Term AF is the new cohort. Other comparisons are retrospective. Orange indicates a failed check.",
        fontsize=9.4,
        color="#455870",
    )
    fig.savefig(REPORT / "vf-comparison.png")


if __name__ == "__main__":
    freeze = read("vf-frozen")
    rows = {
        db: summarize(db, freeze["primary"])
        for db in [freeze["external"]["dataset"], *freeze["retrospective"]]
    }
    save(REPORT / "vf-summary.json", rows)
    plot(rows)
