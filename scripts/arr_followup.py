"""Recheck the consistency rule and compare on independent detector failures."""

from pathlib import Path
import numpy as np
from scripts.arr_cache import cache, split, fresh
from scripts.arr_repeat import cohort
from scripts.arr_data import manifest, previous, download
from scripts.dro_report import read
from scripts.rsn_metrics import reference, measure, align
from scripts.rsn_report import interval
from scripts.vft_metrics import summary
from scripts.verify_assets import digest
from src.arr_consistency import stable
from src.research import REPORT, save


def sources():
    files = [
        Path("scripts/arr_followup.py"),
        Path("scripts/arr_repeat.py"),
        Path("src/arr_consistency.py"),
        Path("configs/arr-repeat.json"),
        REPORT / "arr-frozen.json",
        REPORT / "arr-records.json",
        REPORT / "arr-summary.json",
    ]
    return {f.as_posix(): digest(f) for f in files}


def groups():
    return dict(
        replay=split()["replay"],
        fresh=fresh(),
        confirmation=[k for k, r in cohort()["yield"].items() if r["sparse"]],
    )


def score(k, role, hashes, cfg, earlier):
    download((k, hashes))
    with np.load(cache(k)) as f:
        if f["role"].item() != role or "y" in f.files:
            raise ValueError("Invalid patient role")
        p, labels, idx, x = [f[key] for key in ("p", "labels", "idx", "x")]
    policies, s, n = stable(labels, idx, x, cfg)
    times, y = reference(k)
    output = dict(candidates=len(idx), peaks=len(p))
    for t in (36, 54):
        baseline = measure(p, times, y, t, labels)
        truth = align(p, times, y, t)[idx]
        row = dict(
            before=baseline["cm"],
            covered_fp=baseline["unmatched"] - baseline["outside"],
            candidates=np.bincount(truth, minlength=6),
        )
        for name, calls in policies.items():
            current = measure(p, times, y, t, calls)["cm"]
            np.testing.assert_array_equal(current[:, [2, 3, 5, 6]], baseline["cm"][:, [2, 3, 5, 6]])
            np.testing.assert_array_equal(current.sum(1), baseline["cm"].sum(1))
            delta = current[:, :2] - baseline["cm"][:, :2]
            row[name] = dict(
                delta=delta,
                calls=np.bincount(calls[idx], minlength=5)[:2],
                unknown=np.bincount(calls[idx][truth == 4], minlength=5)[:2],
            )
        if role in earlier:
            prev = earlier[role][k][str(t)]
            np.testing.assert_array_equal(prev["before"], row["before"])
            np.testing.assert_array_equal(prev["full"]["delta"], row["first"]["delta"])
        if t == 36:
            recognized = truth != 4
            output["calibration"] = {}
            for key, probs, label in (("s", s, 1), ("n", n, 0)):
                error = (truth[recognized] == label).astype(float) - probs[recognized]
                output["calibration"][key] = dict(
                    count=len(error),
                    squared=float(error @ error),
                    bins=np.bincount(
                        np.minimum((probs[recognized] * 10).astype(int), 9), weights=error, minlength=10
                    ),
                )
        output[str(t)] = row
    return output


def compare(rows, t):
    data = [r[t] for r in rows.values()]
    base = np.array([r["before"] for r in data])
    out = dict(
        patients=len(rows),
        peaks=sum(r["peaks"] for r in rows.values()),
        candidates=np.sum([r["candidates"] for r in data], axis=0),
        before=summary(base.sum(0)),
        covered_fp=sum(r["covered_fp"] for r in data),
    )
    for name in ("first", "stable"):
        delta = np.array([r[name]["delta"] for r in data])
        after = base.copy()
        after[:, :, :2] += delta
        after[:, :, 4] -= delta.sum(2)
        if (after < 0).any() or (delta < 0).any():
            raise ValueError("Unprotected change")
        result = summary(after.sum(0))
        result.update(
            calls=np.sum([r[name]["calls"] for r in data], axis=0),
            unknown=np.sum([r[name]["unknown"] for r in data], axis=0),
            additions=delta.sum(0),
        )
        for j, c in enumerate("NS"):
            gain = delta[:, j, j]
            tp = base[:, j, j]
            old = base[:, :, j].sum(1)
            extra = delta[:, :, j].sum(1)
            result[c].update(
                helped=int((gain > 0).sum()),
                first_correct=int(((tp == 0) & (gain > 0)).sum()),
                precision_losses=int((gain * old < tp * extra).sum()),
                patients_with_errors=int((extra > gain).sum()),
                recall_gain_ci=interval(gain, base[:, j].sum(1)),
            )
        out[name] = result
    for name in ("s", "n"):
        values = [r["calibration"][name] for r in rows.values()]
        total = sum(v["count"] for v in values)
        if total:
            out[name + "_scores"] = dict(
                count=total,
                brier=sum(v["squared"] for v in values) / total,
                calibration_error=float(
                    np.abs(np.sum([v["bins"] for v in values], axis=0)).sum() / total
                ),
            )
    return out


def report(rows):
    return {role: {t: compare(subset, t) for t in ("36", "54")} for role, subset in rows.items()}


if __name__ == "__main__":
    cfg = read("arr-frozen")
    earlier = read("arr-records")
    keys = {**previous(), **manifest()["records"], **cohort()["records"]}
    rows = {
        role: {k: score(k, role, keys[k], cfg, earlier) for k in patients}
        for role, patients in groups().items()
    }
    save(REPORT / "arr-followup.json", dict(groups=report(rows), records=rows, sources=sources()))
