"""Paired patient replay with explicit detector, S, and protected class outcomes."""

from pathlib import Path
from hashlib import sha256
import numpy as np
from scripts.cpa_data import manifest as first, ROOT, relative
from scripts.cpa_repeat import manifest as second
from scripts.rsn_data import manifest
from scripts.rsn_stress import manifest as stress
from scripts.rsn_candidates import path
from scripts.rsn_metrics import reference, measure, pooled
from scripts.verify_assets import digest
from src.rsn import timelines
from src.research import REPORT, save


def sources():
    files = [
        Path("src/rsn.py"),
        REPORT / "cpa-frozen.json",
        REPORT / "cpa-followup.json",
        Path("src/cpa_followup.py"),
        *(
            Path(f"scripts/rsn_{name}.py")
            for name in ("data", "stress", "baseline", "candidates", "metrics", "report")
        ),
        *(Path(f"configs/{name}.json") for name in ("cpa", "cpa-repeat", "rsn", "rsn-stress")),
    ]
    return {f.as_posix(): digest(f) for f in files}


def groups():
    return dict(replay={**first(), **second()}, consecutive=manifest(), enriched=stress())


def score(k, hashes):
    for ext, h in hashes.get("hashes", hashes).items():
        if sha256((ROOT / relative(k)).with_suffix("." + ext).read_bytes()).hexdigest() != h:
            raise ValueError("Source mismatch")
    with np.load(path(k)) as f:
        a = dict(f)
    grids = timelines(a)
    times, labels = reference(k)
    output = dict(reference=np.bincount(labels, minlength=5))
    for t in (36, 54):
        baseline = measure(a["p"], times, labels, t, a["pred"])
        rows = dict(original=baseline)
        if "q" in a:
            rows["clip"] = measure(a["clip"], times, labels, t)
            for name, (p, pred) in grids.items():
                if name != "original":
                    rows[name] = measure(p, times, labels, t, pred)
        output[str(t)] = rows
    return output


def interval(delta, support):
    rng = np.random.default_rng(42)
    idx = rng.integers(len(delta), size=(10000, len(delta)))
    den = support[idx].sum(1)
    gain = delta[idx].sum(1)
    return np.percentile(gain[den > 0] / den[den > 0], [2.5, 97.5]) if den.any() else None


def aggregate(records, t):
    rows = [r[t] for r in records.values()]
    result = dict(
        patients=len(rows),
        eligible=sum("targeted" in r for r in rows),
        reference=np.sum([r["reference"] for r in records.values()], axis=0),
    )
    before = np.stack([r["original"]["cm"] for r in rows])
    for key in ("original", "clip", "normalized", "verified", "selective", "targeted"):
        subset = [r.get(key, r["original"]) for r in rows]
        if key == "clip":
            subset = [{k: v for k, v in row.items() if k != "cm"} for row in subset]
        summary = pooled(subset)
        delta_fp = np.array(
            [
                b["unmatched"] - b["outside"] - r["original"]["unmatched"] + r["original"]["outside"]
                for r, b in zip(rows, subset, strict=True)
            ]
        )
        summary.update(fewer_fp=int((delta_fp < 0).sum()), more_fp=int((delta_fp > 0).sum()))
        result[key] = summary
        if key == "clip":
            continue
        after = np.stack([s["cm"] for s in subset])
        np.testing.assert_array_equal(before[:, :4].sum(2), after[:, :4].sum(2))
        if key in ("targeted", "selective"):
            np.testing.assert_array_equal(before[:, :, [0, 2, 3]], after[:, :, [0, 2, 3]])
        gain = after[:, 1, 1] - before[:, 1, 1]
        summary.update(
            helped=int((gain > 0).sum()),
            lost=int((gain < 0).sum()),
            added_s_tp=int(gain.sum()),
            added_s_fp=int((after[:, :, 1] - before[:, :, 1]).sum() - gain.sum()),
            recall_gain_ci=interval(gain, before[:, 1].sum(1)),
        )
    return result


def summarize(records):
    report = {}
    for g, keys in groups().items():
        selected = {k: records[k] for k in keys}
        for name, subset in (
            (g, selected),
            (g + "_eligible", {k: r for k, r in selected.items() if "targeted" in r["36"]}),
        ):
            if subset:
                report[name] = {t: aggregate(subset, t) for t in ("36", "54")}
    return report


if __name__ == "__main__":
    import json

    records = {}
    for g, keys in groups().items():
        for k, r in keys.items():
            records[k] = score(k, r)
        print(g, aggregate({k: records[k] for k in keys}, "36")["targeted"]["S"], flush=True)
    file = REPORT / "rsn-records.json"
    lines = [
        json.dumps(k) + ": " + json.dumps(row, default=lambda v: v.tolist(), allow_nan=False)
        for k, row in records.items()
    ]
    file.write_text("{\n" + ",\n".join(lines) + "\n}", encoding="utf-8")
    save(
        REPORT / "rsn-summary.json",
        dict(groups=summarize(records), sources=sources(), records=digest(file)),
    )
