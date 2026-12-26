"""Reconstruct paired changes from archived unit matrices. No local weights needed."""

import json
import numpy as np
from scripts.verify_assets import digest
from scripts.vft_report import audit, NAMES
from src.research import REPORT, save


def summarize(db, cfg):
    prior = REPORT / f"vft-{db}.json"
    if digest(prior) != cfg["cohorts"][db]:
        raise ValueError("Wrong comparator")
    old = json.loads(prior.read_text())
    r = json.loads((REPORT / f"vfc-{db}.json").read_text())
    if (
        r["keys"] != old["keys"]
        or r["primary"] != cfg["primary"]
        or set(r["models"]) != set(cfg["variants"])
    ):
        raise ValueError("Changed cohort or models")
    np.testing.assert_array_equal(r["reference_cm"], old["reference_cm"])
    checked = audit(r)
    result = dict(
        units=checked["units"],
        reference=r["reference"],
        hybrid=r["hybrid"],
        agreement=checked["primary"],
        counts={name: row["confusions"] for name, row in checked["models"].items()},
    )
    primary = r["models"][cfg["primary"]]
    hybrid = old["models"]["hybrid"]
    if any(hybrid[k] != v for k, v in r["hybrid"].items()):
        raise ValueError("Changed prior results")
    if any(
        result["agreement"][k] != result[model][k] for k in "NS" for model in ("reference", "hybrid")
    ):
        raise ValueError("Protected class changed")
    for model, pair in (("reference", primary["paired"]), ("hybrid", r["vs_hybrid"])):
        d = np.asarray(primary["delta_V_by_unit"])
        if model == "hybrid":
            d = d - np.asarray(hybrid["delta_V_by_unit"])
        changes = d[:, 3] - d[:, 2]
        delta = primary["confusions"] - result[model]["confusions"]
        if changes.sum() != delta:
            raise ValueError("Inconsistent error change")
        for direction, mask in (("improved", changes < 0), ("worse", changes > 0)):
            if np.asarray(r["keys"])[mask].tolist() != pair[direction]:
                raise ValueError("Inconsistent unit counts")
        result["vs_" + model] = dict(
            delta=delta,
            relative=delta / result[model]["confusions"],
            interval=pair["delta"]["interval"],
            improved=len(pair["improved"]),
            worse=len(pair["worse"]),
            by_unit=dict(zip(r["keys"], changes.tolist(), strict=True)),
        )
    return result


def chart(rows):
    from matplotlib.figure import Figure
    from matplotlib.ticker import StrMethodFormatter

    fig = Figure(figsize=(10.5, 4.7), facecolor="white")
    navy = "#172d46"
    fig.text(
        0.04, 0.9, "V and F errors on the two target cohorts", fontsize=17, color=navy, weight="bold"
    )
    fig.text(
        0.04,
        0.82,
        "Counts include both directions. Each panel has its own scale. Lower is better.",
        fontsize=11,
        color="#40566d",
    )
    colors = ["#7793ad", "#bc592e", "#087665"]
    for i, db in enumerate(("svdb", "ltdb")):
        r = rows[db]
        ax = fig.add_axes([0.065 + 0.49 * i, 0.28, 0.39, 0.39])
        ax.set_title(
            f"{NAMES[db]}  /  {r['units']} records", loc="left", pad=12, color=navy, weight="bold"
        )
        vals = [r[name]["confusions"] for name in ("reference", "hybrid", "agreement")]
        ax.bar(range(3), vals, color=colors, width=0.64)
        ax.set_xticks(range(3), ["Five-class", "Prior hybrid", "Contrastive"])
        ax.set_ylim(0, 1.22 * max(vals))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=navy)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e6edf2")
        for j, v in enumerate(vals):
            ax.text(
                j, v + max(vals) * 0.035, f"{v:,}", ha="center", color=navy, weight="bold", fontsize=11
            )
        delta = r["vs_reference"]
        lo, hi = delta["interval"]
        ax.text(
            0,
            -0.43,
            f"Change vs five-class   {delta['delta']:+,}   (95% interval {lo:+.0f} to {hi:+.0f})",
            transform=ax.transAxes,
            color=navy,
            fontsize=10,
        )
    fig.text(
        0.04,
        0.035,
        "Retrospective replay   /   Paired record bootstrap   /   N and S calls held fixed",
        color="#40566d",
        fontsize=9,
    )
    fig.savefig(REPORT / "vfc-comparison.png", dpi=145)


if __name__ == "__main__":
    cfg = json.loads((REPORT / "vfc-frozen.json").read_text())
    rows = {db: summarize(db, cfg) for db in NAMES}
    save(REPORT / "vfc-summary.json", rows)
    chart(rows)
