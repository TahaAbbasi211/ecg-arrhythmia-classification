"""Reconcile classified X events with the same selective timeline at both tolerances."""

from pathlib import Path
import numpy as np
from scripts.arr_cache import split, fresh, cache
from scripts.arr_data import manifest, previous, download
from scripts.dro_report import read
from scripts.rsn_metrics import reference, align, measure
from scripts.rsn_report import interval
from scripts.vft_metrics import summary
from scripts.verify_assets import digest
from src.arr_policy import classify
from src.research import REPORT, save


def sources():
    files = [
        REPORT / "arr-frozen.json",
        REPORT / "rsn-records.json",
        Path("configs/arr.json"),
        *map(
            Path,
            (
                "src/arr.py",
                "src/arr_policy.py",
                "src/rsn.py",
                "scripts/rsn_candidates.py",
                "scripts/arr_data.py",
                "scripts/arr_train.py",
                "scripts/arr_cache.py",
                "scripts/arr_report.py",
            ),
        ),
    ]
    return {f.as_posix(): digest(f) for f in files}


def record(k, role, hashes, cfg, earlier):
    download((k, hashes))
    with np.load(cache(k)) as f:
        if f["role"].item() != role or "y" in f.files:
            raise ValueError("Unexpected evaluation role or exposed labels")
        p, labels, idx, x = [f[c] for c in ("p", "labels", "idx", "x")]
    policies, s, n = classify(labels, idx, x, cfg)
    times, y = reference(k)
    output = dict(candidates=len(idx), peaks=len(p))
    for t in (36, 54):
        baseline = measure(p, times, y, t, labels)
        if role == "replay":
            for key, v in baseline.items():
                np.testing.assert_array_equal(v, earlier[k][str(t)]["selective"][key])
        truth = align(p, times, y, t)[idx]
        recognized = truth != 4
        row = dict(
            before=baseline["cm"],
            unmatched=baseline["unmatched"],
            outside=baseline["outside"],
            candidates=np.bincount(truth, minlength=6),
        )
        for name, policy in policies.items():
            cm = measure(p, times, y, t, policy)["cm"]
            np.testing.assert_array_equal(cm[:, [2, 3, 5, 6]], baseline["cm"][:, [2, 3, 5, 6]])
            np.testing.assert_array_equal(cm.sum(1), baseline["cm"].sum(1))
            delta = cm[:, :2] - baseline["cm"][:, :2]
            if (delta < 0).any():
                raise ValueError("Changed a protected prediction")
            row[name] = dict(
                delta=delta,
                unknown=np.bincount(policy[idx][~recognized], minlength=5)[:2],
                calls=np.bincount(policy[idx], minlength=5)[:2],
            )
        if t == 36:
            output["confidence"] = {}
            for name, prob, label in (("s", s, 1), ("n", n, 0)):
                est = prob[recognized]
                error = (truth[recognized] == label).astype(float) - est
                output["confidence"][name] = dict(
                    count=len(est),
                    squared=float(error @ error),
                    residual=np.bincount(
                        np.minimum((est * 10).astype(int), 9), weights=error, minlength=10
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
        covered_fp=sum(r["unmatched"] - r["outside"] for r in data),
    )
    for name in ("confidence_only", "strict", "s_only", "full"):
        delta = np.array([r[name]["delta"] for r in data])
        after = base.copy()
        after[:, :, :2] += delta
        after[:, :, 4] -= delta.sum(2)
        if (after < 0).any():
            raise ValueError("Excess changes")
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
                fewer_correct=int((gain < 0).sum()),
                new_patients=int(((tp == 0) & (gain > 0)).sum()),
                precision_losses=int((gain * old < tp * extra).sum()),
                patients_with_errors=int((extra > gain).sum()),
                recall_gain_ci=interval(gain, base[:, j].sum(1)),
            )
        out[name] = result
    for name in ("s", "n"):
        values = [r["confidence"][name] for r in rows.values()]
        total = sum(v["count"] for v in values)
        if total:
            out[name + "_scores"] = dict(
                count=total,
                brier=sum(v["squared"] for v in values) / total,
                calibration_error=float(
                    np.abs(np.sum([v["residual"] for v in values], axis=0)).sum() / total
                ),
            )
    return out


def report(rows):
    return {role: {t: compare(subset, t) for t in ("36", "54")} for role, subset in rows.items()}


if __name__ == "__main__":
    cfg = read("arr-frozen")
    if cfg["roles"] != split():
        raise ValueError("Changed development roles")
    earlier = read("rsn-records")
    keys = {**previous(), **manifest()["records"]}
    rows = {
        role: {k: record(k, role, keys[k], cfg, earlier) for k in patients}
        for role, patients in (("replay", split()["replay"]), ("fresh", fresh()))
    }
    save(REPORT / "arr-records.json", rows)
    save(
        REPORT / "arr-summary.json",
        dict(groups=report(rows), sources=sources(), records=digest(REPORT / "arr-records.json")),
    )
