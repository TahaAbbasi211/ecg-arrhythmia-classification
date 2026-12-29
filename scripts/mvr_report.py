"""Re-match complete timelines and quantify patient coverage and concentration."""

from pathlib import Path
import numpy as np
from scripts.arr_cache import split
from scripts.arr_followup import groups as legacy
from scripts.dro_report import read
from scripts.mvr_cache import cache, replay, challenge
from scripts.mvr_data import selection, historical, download
from scripts.rsn_metrics import reference, align, measure
from scripts.rsn_report import interval
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.mvr_policy import evaluate
from src.research import REPORT, save


def sources():
    files = [REPORT / f"{name}.json" for name in ("arr-followup", "arr-frozen", "mvr-frozen")]
    files += [Path(f"configs/{name}.json") for name in ("mvr", "mvr-consecutive")]
    files += [
        Path(f"src/{name}.py")
        for name in ("mvr", "mvr_policy", "mvr_scores", "arr", "arr_consistency", "rsn")
    ]
    files += [Path(f"scripts/mvr_{name}.py") for name in ("cache", "train", "data", "report")]
    return {f.as_posix(): digest(f) for f in files}


def groups():
    return dict(replay=replay(), challenge=challenge(), consecutive=challenge(True))


def expected(row):
    before = np.array(row["before"])
    delta = np.array(row["stable"]["delta"])
    before[:, :2] += delta
    before[:, 4] -= delta.sum(1)
    return before


def score(k, role, hashes, cfg, earlier):
    download((k, hashes))
    with np.load(cache(k)) as f:
        if f["role"].item() != role or set(f.files) != {"p", "base", "x", "q", "existing", "role"}:
            raise ValueError("Unexpected patient role or data")
        a = dict(f)
    grids, prob = evaluate(a, cfg)
    times, y = reference(k)
    output = dict(candidates=len(a["q"]), existing=a["existing"].sum(), calibration={})
    # Candidate calibration is estimated on the whole pre-decision proposal set.
    truth = align(a["q"], times, y, 36)
    known = truth != 4
    for name, p in prob.items():
        label = 1 if name.endswith("S") else 2
        error = (truth[known] == label).astype(float) - p[known]
        output["calibration"][name] = dict(
            count=len(error),
            squared=float(error @ error),
            bins=np.bincount(np.minimum((p[known] * 10).astype(int), 9), weights=error, minlength=10),
        )
    for t in (36, 54):
        baseline = measure(a["p"], times, y, t, a["base"])
        if role == "replay":
            np.testing.assert_array_equal(baseline["cm"], expected(earlier[k][str(t)]))
        row = dict(before=baseline)
        for name, (p, pred) in grids.items():
            current = measure(p, times, y, t, pred)
            cm = current["cm"]
            np.testing.assert_array_equal(cm[:, [0, 3, 6]], baseline["cm"][:, [0, 3, 6]])
            np.testing.assert_array_equal(cm[:4].sum(1), baseline["cm"][:4].sum(1))
            if (cm[:, 1:3] < baseline["cm"][:, 1:3]).any():
                raise ValueError("Earlier classifications changed")
            delta = np.bincount(pred, minlength=7) - np.bincount(a["base"], minlength=7)
            current.update(calls=delta[1:3], added_peaks=len(p) - len(a["p"]))
            row[name] = current
        output[str(t)] = row
    return output


def compare(rows, t):
    data = [r[t] for r in rows.values()]
    base = np.array([r["before"]["cm"] for r in data])
    out = dict(
        patients=len(rows),
        candidates=sum(r["candidates"] for r in rows.values()),
        existing=sum(r["existing"] for r in rows.values()),
    )
    for name in ("before", "score_only", "morphology", "balanced"):
        after = np.array([r[name]["cm"] for r in data])
        result = summary(after.sum(0))
        result.update(
            cm=after.sum(0),
            matches=np.sum([r[name]["matches"] for r in data], axis=0),
            unmatched=sum(r[name]["unmatched"] for r in data),
            covered_fp=sum(r[name]["unmatched"] - r[name]["outside"] for r in data),
        )
        out[name] = result
        if name == "before":
            continue
        result.update(
            added_peaks=sum(r[name]["added_peaks"] for r in data),
            calls=np.sum([r[name]["calls"] for r in data], axis=0),
        )
        for j, c in enumerate("SV", 1):
            delta = after[:, :, j] - base[:, :, j]
            gain = delta[:, j]
            extra = delta.sum(1)
            tp = base[:, j, j]
            previous = base[:, :, j].sum(1)
            total = gain.sum()
            result[c].update(
                additions=delta.sum(0),
                helped=int((gain > 0).sum()),
                first_correct=int(((gain > 0) & (tp == 0)).sum()),
                precision_losses=int((gain * previous < extra * tp).sum()),
                patients_with_errors=int((extra > gain).sum()),
                largest=int(gain.max()),
                without_largest=int(total - gain.max()),
                largest_share=float(gain.max() / total) if total else None,
                recall_gain_ci=interval(gain, base[:, j].sum(1)),
            )
    for name in ("S", "V", "raw_S", "raw_V"):
        values = [r["calibration"][name] for r in rows.values()]
        total = sum(v["count"] for v in values)
        if total:
            out[name + "_scores"] = dict(
                count=total,
                brier=sum(v["squared"] for v in values) / total,
                ece=float(np.abs(np.sum([v["bins"] for v in values], axis=0)).sum() / total),
            )
    return out


def report(rows):
    return {
        role: {t: compare(subset, t) for t in ("36", "54")} for role, subset in rows.items() if subset
    }


if __name__ == "__main__":
    cfg = read("mvr-frozen")
    if cfg["roles"] != split():
        raise ValueError("Changed development roles")
    old = read("arr-followup")["records"]
    earlier = {k: old[role][k] for role, keys in legacy().items() for k in keys}
    keys = {**historical(), **selection()["records"], **selection(True)["records"]}
    rows = {}
    for role, patients in groups().items():
        rows[role] = {k: score(k, role, keys[k], cfg, earlier) for k in patients}
        print(role, len(patients), flush=True)
    save(REPORT / "mvr-records.json", rows)
    save(
        REPORT / "mvr-summary.json",
        dict(groups=report(rows), records=digest(REPORT / "mvr-records.json"), sources=sources()),
    )
