"""Audit per-unit referral counts against the archived routing baseline."""

import json
import numpy as np
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from scripts.vft_report import NAMES
from scripts.vfs_metrics import reviewed, measure, paired
from src.research import REPORT, save


def audit(db, cfg):
    prior = REPORT / f"vfa-routing-{db}.json"
    if digest(prior) != cfg["cohorts"][db]:
        raise ValueError("Archived routing changed")
    old = json.loads(prior.read_text())
    row = json.loads((REPORT / f"vfs-{db}.json").read_text())
    if (
        row["keys"] != old["keys"]
        or row["fs"] != old["fs"]
        or row["primary"] != cfg["primary"]
        or set(row["models"]) != set(cfg["variants"])
    ):
        raise ValueError("Changed evaluation")
    base = np.array(old["reference_cm"])
    diff = np.array(old["models"]["routed"]["delta_V_by_unit"])
    base[:, :, 2] += diff
    base[:, :, 3] -= diff
    np.testing.assert_array_equal(base, row["reference_cm"])
    if row["reference"] != summary(base.sum(0)):
        raise ValueError("Inconsistent comparator")
    result = dict(reference=row["reference"], units=len(row["keys"]), models={})
    for name, value in row["models"].items():
        refs = np.asarray(value["by_unit"])
        if refs[:, 4].any() or (
            row["fs"] < 180 and name != "all_rates" and (refs.any() or value["ignored_Q"])
        ):
            raise ValueError("Invalid referral")
        after = reviewed(base, refs)
        for a, b in zip(base, after, strict=True):
            for left, right in ((a, b), (a[:4, :5], b[:4, [0, 1, 2, 3, 4, 6]])):
                before_metrics, after_metrics = summary(left), summary(right)
                if any(before_metrics[k] != after_metrics[k] for k in "NSV"):
                    raise ValueError("N, S or V changed")
        metrics = measure(base.sum(0), refs.sum(0))
        for key, v in metrics.items():
            np.testing.assert_equal(v, value[key])
        delta = paired(base, refs)
        for key, test in delta.items():
            expected = value["paired"][key]
            if expected["valid"] != test["valid"]:
                raise ValueError("Changed valid bootstrap draws")
            if test["valid"]:
                np.testing.assert_allclose(test["interval"], expected["interval"])
        changed = refs.sum(1)
        result["models"][name] = dict(
            **metrics,
            paired=delta,
            units_changed=int((changed > 0).sum()),
            largest=int(changed.max()),
            remaining=int(changed.sum() - changed.max()),
        )
    return result


def chart(rows):
    from matplotlib.figure import Figure

    navy = "#172d46"
    fig = Figure(figsize=(10.5, 4.7), facecolor="white")
    fig.text(0.05, 0.9, "Which F alerts went to review?", weight="bold", fontsize=17, color=navy)
    fig.text(
        0.05,
        0.81,
        "Each count is a routed F prediction. A reviewed event remains unresolved.",
        fontsize=11,
        color=navy,
    )
    ax = fig.add_axes([0.04, 0.23, 0.92, 0.52])
    ax.set_axis_off()
    pos = (0.01, 0.36, 0.53, 0.69, 0.83, 0.98)
    for i, db in enumerate([None, "mitdb", "edb", "svdb", "ltdb", "ltafdb"]):
        if db is None:
            cells = ["Cohort", "Initial F", "Reviewed", "True F lost", "Retained", "F1 change"]
        else:
            row = rows[db]
            prior = row["reference"]["F"]
            new = row["models"]["review"]
            delta = 100 * (new["F"]["f1"] - prior["f1"])
            cells = [
                NAMES[db],
                format(prior["predicted"], ","),
                str(new["review"]),
                str(new["lost"]),
                format(new["F"]["predicted"], ","),
                f"{delta:+.2f} pp" if delta else "0" if prior["support"] else "n/a",
            ]
        y = 0.92 - i * 0.16
        if i % 2:
            ax.axhspan(y - 0.075, y + 0.075, color="#edf3f7")
        for j, (x, label) in enumerate(zip(pos, cells, strict=True)):
            ax.text(
                x,
                y,
                label,
                ha="right" if j else "left",
                va="center",
                color="#006e67" if i in (1, 2) and j == 5 else navy,
                weight="bold" if i == 0 or j == 5 else "normal",
                fontsize=10.6,
            )
    ax.set_ylim(0, 1)
    fig.text(
        0.05,
        0.13,
        "F1 changes are in percentage points. All 128 Hz decisions were retained by design.",
        fontsize=10,
        color=navy,
    )
    fig.text(
        0.05,
        0.066,
        "The two strict DS2 referrals came from patient 105. Long Term AF has no reference F events.",
        fontsize=10,
        color=navy,
    )
    fig.savefig(REPORT / "vfs-comparison.png", dpi=140)


if __name__ == "__main__":
    cfg = json.loads((REPORT / "vfs-frozen.json").read_text())
    rows = {db: audit(db, cfg) for db in NAMES}
    save(REPORT / "vfs-summary.json", rows)
    chart(rows)
