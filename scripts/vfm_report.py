"""Check paired replay and compare the mixture with each expert."""

import json
import numpy as np
from scripts.vft_report import NAMES, audit
from src.research import REPORT, save


def summarize(db, cfg):
    r = json.loads((REPORT / f"vfm-{db}.json").read_text())
    if (
        set(r["models"]) != set(cfg["variants"]) | {"agreement", "hybrid"}
        or r["primary"] != cfg["primary"]
    ):
        raise ValueError("Unexpected replay configuration")
    audit(r)
    main = r["models"][r["primary"]]
    result = dict(
        units=len(r["keys"]),
        reference=r["reference"],
        counts={k: v["confusions"] for k, v in r["models"].items()},
        uncertainty=r["uncertainty"],
        sources=r["sources"],
    )
    for name in ("hybrid", "agreement", "moe"):
        row = r["models"][name]
        result[name] = {k: row[k] for k in r["reference"]}
        if any(result[name][k] != r["reference"][k] for k in "NS"):
            raise ValueError("Changed protected metrics")
        if name == "moe":
            continue
        change = np.asarray(main["delta_V_by_unit"]) - np.asarray(row["delta_V_by_unit"])
        delta = change[:, 3] - change[:, 2]
        detail = r["paired"][name]
        if delta.sum() != main["confusions"] - row["confusions"]:
            raise ValueError("Inconsistent totals")
        for key, mask in (("improved", delta < 0), ("worse", delta > 0)):
            if np.asarray(r["keys"])[mask].tolist() != detail[key]:
                raise ValueError("Inconsistent paired results")
        result["vs_" + name] = dict(
            delta=int(delta.sum()),
            interval=detail["delta"]["interval"],
            by_unit={k: int(v) for k, v in zip(r["keys"], delta, strict=True) if v},
        )
    return result


def chart(rows):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.8, 5.25), facecolor="white")
    navy = "#172d46"
    fig.text(0.04, 0.91, "V and F errors across four cohorts", color=navy, weight="bold", fontsize=17)
    fig.text(
        0.04,
        0.84,
        "Lower counts are better. Each panel uses a separate scale.",
        color="#40566d",
        fontsize=11,
    )
    for i, db in enumerate(("mitdb", "edb", "svdb", "ltdb")):
        ax = fig.add_axes([0.055 + 0.246 * i, 0.3, 0.195, 0.38])
        ax.set_title(NAMES[db], color=navy, weight="bold", pad=12, fontsize=11)
        values = [rows[db]["counts"][k] for k in ("hybrid", "agreement", "moe")]
        ax.bar(range(3), values, width=0.72, color=["#4874a0", "#bf642f", "#087665"])
        ax.set_ylim(0, 1.22 * max(values))
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.set_xticks(range(3), ["T", "C", "MoE"])
        ax.tick_params(length=0, pad=6, colors=navy)
        for j, v in enumerate(values):
            ax.text(
                j, v + max(values) * 0.025, f"{v:,}", ha="center", color=navy, weight="bold", fontsize=10
            )
        ax.text(
            0.5,
            -0.31,
            f"{rows[db]['vs_agreement']['delta']:+,} vs C",
            transform=ax.transAxes,
            ha="center",
            color=navy,
        )
    fig.text(
        0.04,
        0.105,
        "T   Transformer          C   Contrastive agreement          MoE   Mixture with sampling-rate guard",
        weight="bold",
        color=navy,
    )
    fig.text(
        0.04,
        0.045,
        "Retrospective replay   /   N and S unchanged   /   The 128 Hz guard overrides learned routing on SVDB and long-term ECG.",
        color="#40566d",
        fontsize=9,
    )
    fig.savefig(REPORT / "vfm-comparison.png", dpi=140)


if __name__ == "__main__":
    cfg = json.loads((REPORT / "vfm-frozen.json").read_text())
    rows = {db: summarize(db, cfg) for db in NAMES}
    save(REPORT / "vfm-summary.json", rows)
    chart(rows)
