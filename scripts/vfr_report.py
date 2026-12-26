"""Check paired replay and plot corrected V and lost F decisions."""

import json
import numpy as np
from scripts.verify_assets import digest
from scripts.vft_report import NAMES, audit
from src.research import REPORT, save


def summarize(db, cfg):
    prior = REPORT / f"vfm-{db}.json"
    if digest(prior) != cfg["cohorts"][db]:
        raise ValueError("Mixture archive changed")
    old = json.loads(prior.read_text())
    r = json.loads((REPORT / f"vfr-{db}.json").read_text())
    if (
        r["keys"] != old["keys"]
        or r["primary"] != cfg["primary"]
        or set(r["models"]) != set(cfg["variants"])
    ):
        raise ValueError("Unexpected replay configuration")
    base = np.array(old["reference_cm"])
    delta = np.array(old["models"]["moe"]["delta_V_by_unit"])
    base[:, :, 2] += delta
    base[:, :, 3] -= delta
    np.testing.assert_array_equal(base, r["reference_cm"])
    result = audit(r)
    for k in "NS":
        if old["reference"][k] != result["primary"][k]:
            raise ValueError("Changed protected class")
    main = r["models"][r["primary"]]
    result["switches_by_truth"] = main["switches_by_truth"]
    result["pair_AP"] = r["pair_AP"]
    return result


def chart(rows):
    from matplotlib.figure import Figure

    navy = "#172d46"
    fig = Figure(figsize=(10.5, 4.7), facecolor="white")
    fig.text(0.04, 0.90, "Which V and F labels changed?", fontsize=17, color=navy, weight="bold")
    fig.text(
        0.04,
        0.81,
        "Five archived cohorts   /   Comparison with the frozen mixture of experts",
        color="#40566d",
        fontsize=11,
    )
    ax = fig.add_axes([0.035, 0.16, 0.93, 0.58])
    ax.set_axis_off()
    pos = [0.02, 0.37, 0.53, 0.67, 0.81, 0.97]
    headers = ["Cohort", "Corrected V", "Lost F", "Prior errors", "New errors", "Net change"]
    for j, (x, label) in enumerate(zip(pos, headers, strict=True)):
        ax.text(x, 0.93, label, ha="right" if j else "left", va="center", color=navy, weight="bold")
    for i, db in enumerate(["svdb", "ltdb", "mitdb", "edb", "ltafdb"]):
        row = rows[db]
        before = row["reference"]["confusions"]
        after = row["primary"]["confusions"]
        gain, loss = row["switches_by_truth"][1][2:4]
        if after != before - gain + loss:
            raise ValueError("Unexpected change direction")
        cells = [
            NAMES[db],
            f"{gain:,}",
            f"{loss:,}" if db != "ltafdb" else "—",
            f"{before:,}",
            f"{after:,}",
            f"{after - before:+,}" if after != before else "0",
        ]
        y = 0.76 - i * 0.165
        ax.axhspan(y - 0.075, y + 0.075, color="#edf3f7" if i % 2 == 0 else "white")
        for j, (x, label) in enumerate(zip(pos, cells, strict=True)):
            color = navy if j != 5 or before == after else "#087665" if after < before else "#bc4725"
            ax.text(
                x,
                y,
                label,
                ha="right" if j else "left",
                va="center",
                color=color,
                fontsize=11,
                weight="bold" if j == 5 else "normal",
            )
    ax.set_ylim(0, 1)
    fig.text(
        0.05,
        0.075,
        "Counts cover V labeled F and F labeled V. Negative changes indicate fewer errors. Long Term AF has no F references.",
        color="#40566d",
        fontsize=9,
    )
    fig.savefig(REPORT / "vfr-comparison.png", dpi=145)


if __name__ == "__main__":
    cfg = json.loads((REPORT / "vfr-frozen.json").read_text())
    rows = {db: summarize(db, cfg) for db in NAMES}
    save(REPORT / "vfr-summary.json", rows)
    chart(rows)
