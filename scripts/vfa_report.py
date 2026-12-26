"""Audit the fixed prototype study and its exploratory follow-up separately."""

import json
import numpy as np
from scripts.verify_assets import digest
from scripts.vft_report import NAMES, audit
from src.research import REPORT, save


def summarize(db, cfg):
    prior = REPORT / f"vfr-{db}.json"
    if digest(prior) != cfg["cohorts"][db]:
        raise ValueError("Multi-resolution archive changed")
    old = json.loads(prior.read_text())
    base = np.array(old["reference_cm"])
    delta = np.array(old["models"]["multirate"]["delta_V_by_unit"])
    base[:, :, 2] += delta
    base[:, :, 3] -= delta
    result = {}
    for prefix, primary, names in (
        ("vfa", cfg["primary"], cfg["variants"]),
        ("vfa-routing", "arbitrated", ["routed", "arbitrated"]),
    ):
        data = json.loads((REPORT / f"{prefix}-{db}.json").read_text())
        if (
            data["keys"] != old["keys"]
            or data["fs"] != old["fs"]
            or data["primary"] != primary
            or set(data["models"]) != set(names)
        ):
            raise ValueError("Unexpected comparison")
        np.testing.assert_array_equal(base, data["reference_cm"])
        checked = audit(data)
        if not result:
            support = data["support"]
            result.update(
                reference=checked["reference"],
                units=checked["units"],
                blocks=len(support),
                ready=sum(b["ready"] for b in support),
                models={},
            )
        elif data["support"] != support:
            raise ValueError("Changed support sets")
        for name, row in data["models"].items():
            switches = np.array(row["switches_by_truth"])
            diff = np.array(row["delta_V_by_unit"]).sum(0)
            diff[4] = switches[1, 4] - switches[0, 4]
            np.testing.assert_array_equal(diff, switches[1] - switches[0])
            if data["fs"] < 180 and name != "all_rates" and switches.any():
                raise ValueError("Lower-rate calls changed")
            result["models"][name] = dict(
                **checked["models"][name], V=row["V"], F=row["F"], switches=switches
            )
        if "versus_routed" in data:
            result["versus_routed"] = data["versus_routed"]
    return result


def chart(rows):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.2, 4.7), facecolor="white")
    navy = "#172d46"
    fig.text(0.05, 0.9, "Change in V/F errors by patient cohort", weight="bold", fontsize=17, color=navy)
    fig.text(
        0.05,
        0.82,
        "Compared with the multi-resolution model. Fewer errors lie to the left of zero.",
        color=navy,
        fontsize=11,
    )
    labels = ["Frozen recovery", "Routing alone*", "Routing with prototypes*"]
    for i, db in enumerate(["mitdb", "edb"]):
        ax = fig.add_axes([0.27 + i * 0.36, 0.28, 0.31, 0.40])
        ax.set_title(NAMES[db], color=navy, weight="bold", fontsize=11)
        ax.axvline(0, color="#8493a3", lw=1)
        for j, k in enumerate(("adapt", "routed", "arbitrated")):
            row = rows[db]["models"][k]
            d = row["delta"]
            lo, hi = row["delta_interval"]
            color = "#006e67" if d < 0 else "#bc4725"
            ax.plot([lo, hi], [j, j], color=color, lw=2)
            ax.scatter(d, j, s=52, color=color, zorder=3)
            ax.text(d, j - 0.18, f"{d:+}", ha="center", color=color, weight="bold")
        ax.set_yticks(range(3), labels if not i else [""] * 3)
        ax.set_ylim(2.45, -0.65)
        ax.set_xlim((-23, 7) if i == 0 else (-65, 20))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=navy)
    fig.text(
        0.05,
        0.12,
        "Lines show 95% paired bootstrap intervals. *Exploratory comparisons reuse previously evaluated cohorts.",
        fontsize=10,
        color=navy,
    )
    fig.text(
        0.05,
        0.055,
        "All three rules retain the original decisions on the 128 Hz cohorts.",
        fontsize=10,
        color=navy,
    )
    fig.savefig(REPORT / "vfa-comparison.png", dpi=140)


if __name__ == "__main__":
    cfg = json.loads((REPORT / "vfa-frozen.json").read_text())
    rows = {db: summarize(db, cfg) for db in NAMES}
    save(REPORT / "vfa-summary.json", rows)
    chart(rows)
