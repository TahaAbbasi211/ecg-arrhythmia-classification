"""Evaluate the frozen policies and measure dependence on individual patients."""

from pathlib import Path
import numpy as np
from scripts.arr_followup import groups as legacy
from scripts.dro_report import read
from scripts.mvr_report import score
from scripts.pim_data import manifest, prior
from scripts.pim_model import settings
from scripts.rsn_report import interval
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.pim_policy import evaluate
from src.research import REPORT, save


def sources():
    files = [
        Path("configs/pim.json"),
        *[Path("src") / f"{s}.py" for s in ("pim", "pim_policy")],
        *[Path("scripts") / f"pim_{s}.py" for s in ("train", "mine", "model", "data", "report")],
        *[REPORT / f"{s}.json" for s in ("pim-frozen", "pim-bank", "mvr-followup", "mvr-frozen")],
        Path("scripts/mvr_report.py"),
        Path("scripts/mvr_repeat.py"),
    ]
    return {p.as_posix(): digest(p) for p in files}


def evaluate_group(fresh, *, policy=evaluate, screen=manifest):
    cfg = settings()
    old = read("mvr-followup")["records"]
    if fresh:
        data = screen()
        keys = data["records"]
        if set(data["yield"]) != set(keys) or set(prior()) & set(keys):
            raise ValueError("Incomplete or overlapping screen")
        # The existing single-lead feature builder uses the repeat cache role.
        roles = {"repeat": [k for k, r in data["yield"].items() if r["sparse"]]}
    else:
        keys = prior()
        roles = {role: list(records) for role, records in old.items()}
    previous = read("arr-followup")["records"]
    earlier = {k: previous[role][k] for role, patients in legacy().items() for k in patients}
    result = {}
    for role, patients in roles.items():
        for k in patients:
            row = score(k, role, keys[k], cfg, earlier, policy=policy)
            for t in ("36", "54"):
                if not fresh:
                    for m in ("before", "refined"):
                        for field, value in row[t][m].items():
                            np.testing.assert_array_equal(value, old[role][k][t][m][field])
                base = row[t]["refined"]["cm"]
                for name in row[t].keys() - {"before", "refined"}:
                    after = row[t][name]["cm"]
                    if (after[:, 1:3] < base[:, 1:3]).any():
                        raise ValueError("Lost a previous S or V prediction")
            result[k] = row
        print(role, len(patients), flush=True)
    return result


def compare(rows, t):
    methods = next(iter(rows.values()))[t]
    matrices = {key: np.array([r[t][key]["cm"] for r in rows.values()]) for key in methods}
    before = matrices["before"]
    base = matrices["refined"]
    out = {}
    for key, cm in matrices.items():
        metrics = summary(cm.sum(0))
        out[key] = metrics
        if key == "before":
            continue
        totals = np.array([r[t][key]["calls"] for r in rows.values()])
        for j, c in enumerate("SV", 1):
            # Keep both the original RR reference and the immediate predecessor.
            total = cm[:, j, j] - before[:, j, j]
            diff = cm[:, :, j] - base[:, :, j]
            gain = diff[:, j]
            added = diff.sum(1)
            old_tp = base[:, j, j]
            pred = base[:, :, j].sum(1)
            support = base[:, j].sum(1)
            unscored = totals[:, j - 1] - (cm[:, :, j] - before[:, :, j]).sum(1)
            if np.any(unscored < 0):
                raise ValueError("More scored additions than calls")
            metrics[c].update(
                supported=int((support > 0).sum()),
                covered=int((cm[:, j, j] > 0).sum()),
                recovered=int(total.sum()),
                beneficiaries=int((total > 0).sum()),
                largest=int(total.max()),
                largest_share=float(total.max() / total.sum()) if total.sum() else None,
                without_largest=int(total.sum() - total.max()),
                unscored=int(unscored.sum()),
                extra=diff.sum(0),
                improved=int((gain > 0).sum()),
                first_correct=int(((old_tp == 0) & (gain > 0)).sum()),
                precision_losses=int((gain * pred < added * old_tp).sum()),
                new_errors=int((added - gain).sum()),
                recall_gain_ci=interval(gain, support),
            )
    return out


def report(rows):
    if not rows:
        raise ValueError("No patients to evaluate")
    return dict(
        patients=len(rows),
        candidates=sum(r["candidates"] for r in rows.values()),
        **{t: compare(rows, t) for t in ("36", "54")},
    )


if __name__ == "__main__":
    groups = {name: evaluate_group(fresh) for name, fresh in (("development", False), ("held", True))}
    save(
        REPORT / "pim-results.json",
        dict(sources=sources(), groups={k: report(rows) for k, rows in groups.items()}, records=groups),
    )
