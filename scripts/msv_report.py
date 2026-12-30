"""Rematch complete timelines for the fixed multiscale rescue study."""

import csv
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.msv_cache import development, held, file
from scripts.msv_data import previous, selection, download
from scripts.rsn_metrics import reference, measure, align
from scripts.rsn_report import interval
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.msv_policy import evaluate
from src.research import REPORT, save


def sources():
    files = [
        Path("configs/msv.json"),
        Path("src/msv.py"),
        Path("src/msv_policy.py"),
        Path("src/pim_timing.py"),
        Path("scripts/rsn_metrics.py"),
        *[Path(f"scripts/msv_{s}.py") for s in ("report", "data", "cache")],
        *[REPORT / f"{s}.json" for s in ("pim-followup", "pim-frozen", "pim-bank", "mvr-frozen")],
    ]
    return {f.as_posix(): digest(f) for f in files}


def score(k, hashes, old=None, policy=evaluate):
    download((k, hashes))
    with np.load(file(k)) as data:
        a = dict(data)
    grids, decision = policy(a)
    t, y = reference(k)
    output = dict(
        candidates=len(a["q"]),
        dense=decision.get("dense", False),
        overrides=int(np.sum(decision.get("override", 0))),
        paired=int(np.sum(decision.get("pairs", 0))),
    )
    for tolerance in (36, 54):
        key = str(tolerance)
        row = {}
        for name, (p, pred) in grids.items():
            current = measure(p, t, y, tolerance, pred)
            cm = current["cm"]
            row[name] = dict(
                cm=cm,
                matches=current["matches"],
                unmatched=current["unmatched"],
                outside=current["outside"],
                calls=np.bincount(pred, minlength=7)[1:3],
            )
            if name == "previous":
                if old is not None:
                    np.testing.assert_array_equal(cm, old[key]["adaptive"]["cm"])
                base = cm
            else:
                np.testing.assert_array_equal(cm[:, [0, 3, 6]], base[:, [0, 3, 6]])
                np.testing.assert_array_equal(cm[:4].sum(1), base[:4].sum(1))
                if (cm[:, 2] < base[:, 2]).any():
                    raise ValueError("Earlier V predictions changed")
        output[key] = row
        if tolerance == 36:
            output["grid_truth"] = np.bincount(align(a["q"], t, y, tolerance), minlength=6)
    return output


def compare(rows, t):
    matrices = {
        name: np.array([r[t][name]["cm"] for r in rows.values()])
        for name in next(iter(rows.values()))[t]
    }
    before = matrices["previous"]
    out = {}
    for name, cm in matrices.items():
        stats = summary(cm.sum(0))
        out[name] = stats
        calls = np.array([r[t][name]["calls"] for r in rows.values()])
        for j, c in enumerate("SV", 1):
            tp = cm[:, j, j]
            support = cm[:, j].sum(1)
            pred = cm[:, :, j].sum(1)
            unscored = calls[:, j - 1] - pred
            if (unscored < 0).any():
                raise ValueError("Inconsistent calls")
            base = before[:, j, j]
            prior = before[:, :, j].sum(1)
            gain = tp - base
            positive = gain.clip(min=0)
            total = positive.sum()
            stats[c].update(
                correct=int(tp.sum()),
                unscored=int(unscored.sum()),
                covered=int((tp > 0).sum()),
                supported=int((support > 0).sum()),
                first=int(((tp > 0) & (base == 0)).sum()),
                lost=int(((tp == 0) & (base > 0)).sum()),
                helped=int((gain > 0).sum()),
                harmed=int((gain < 0).sum()),
                precision_losses=int((tp * prior < base * pred).sum()),
                delta=(cm[:, :, j] - before[:, :, j]).sum(0),
                largest=int(positive.max()),
                largest_share=float(positive.max() / total) if total else None,
                gain_without_largest=int(gain.sum() - positive.max()),
                recall_gain_ci=interval(gain, support),
            )
    return out


def report(rows):
    return dict(
        patients=len(rows),
        dense=sum(bool(r["dense"]) for r in rows.values()),
        candidates=sum(r["candidates"] for r in rows.values()),
        **{t: compare(rows, t) for t in ("36", "54")},
    )


def table(groups):
    text = StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(
        [
            "sample",
            "patient",
            "tolerance_ms",
            "class",
            "references",
            "previous_tp",
            "adaptive_tp",
            "previous_fp",
            "adaptive_fp",
            "change_unscored",
            "dense",
        ]
    )
    for role, rows in groups.items():
        for k, r in sorted(rows.items()):
            for t, ms in (("36", 100), ("54", 150)):
                old, new = [np.array(r[t][s]["cm"]) for s in ("previous", "adaptive")]
                delta = np.array(r[t]["adaptive"]["calls"]) - r[t]["previous"]["calls"]
                for j, c in enumerate("SV", 1):
                    w.writerow(
                        [
                            role,
                            k,
                            ms,
                            c,
                            new[j].sum(),
                            old[j, j],
                            new[j, j],
                            old[:, j].sum() - old[j, j],
                            new[:, j].sum() - new[j, j],
                            delta[j - 1] - (new[:, j] - old[:, j]).sum(),
                            int(r["dense"]),
                        ]
                    )
    return text.getvalue()


def compute(fresh):
    keys = selection()["records"] if fresh else previous()
    reference_rows = (
        {}
        if fresh
        else {k: r for group in read("pim-followup")["records"].values() for k, r in group.items()}
    )
    patients = held() if fresh else development()
    return {k: score(k, keys[k], reference_rows.get(k)) for k in patients}


def archive(records):
    groups = {role: report(rows) for role, rows in records.items()}
    groups["other_development"] = report(
        {k: r for k, r in records["development"].items() if k != "p02833"}
    )
    save(REPORT / "msv-results.json", dict(sources=sources(), groups=groups, records=records))
    (REPORT / "msv-patients.csv").write_text(table(records), encoding="utf-8", newline="")


if __name__ == "__main__":
    archive(dict(development=compute(False), held=compute(True)))
