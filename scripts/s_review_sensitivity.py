"""Patient concentration and review sensitivity on the 60 historical CLD records."""

from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

from scripts.s_review_report import RESULT
from scripts.s_review_train import cohort
from scripts.verify_assets import digest
from src.research import REPORT, save


def capture(keys, fp, flagged):
    """Resample complete patients, keeping zero-call patients in the population."""
    rows = np.array([(fp[k], flagged[k]) for k in keys])
    if not len(rows) or (rows < 0).any() or (rows[:, 1] > rows[:, 0]).any() or not rows[:, 0].sum():
        raise ValueError("Invalid patient counts")
    weights = np.random.default_rng(42).multinomial(
        len(rows), np.full(len(rows), 1 / len(rows)), size=20000
    )
    total, selected = (weights @ rows).T
    valid = total > 0
    values = selected[valid] / total[valid]
    largest = int(rows[:, 1].argmax())
    left = rows.sum(0) - rows[largest]
    return dict(
        patients=len(rows),
        patients_with_fp=int((rows[:, 0] > 0).sum()),
        fp=int(rows[:, 0].sum()),
        flagged_fp=int(rows[:, 1].sum()),
        fraction=rows[:, 1].sum() / rows[:, 0].sum(),
        usable=int(valid.sum()),
        percentiles=np.percentile(values, [2.5, 97.5]),
        largest=keys[largest],
        excluding_largest=dict(fp=left[0], flagged_fp=left[1]),
    )


def run():
    report = json.loads(RESULT.read_text())
    if any(digest(Path(p)) != h for p, h in report["sources"].items()):
        raise ValueError("Stale review audit")
    with (REPORT / "s-review-queue.csv").open() as stream:
        queue = [row for row in csv.DictReader(stream) if row["queue"] == "1"]
    counts = {}
    for role in ("held", "second"):
        counts.update(cohort(role)[1])
    groups = {}
    for ms in ("100", "150"):
        fp = {k: v[2] for (k, t), v in counts.items() if t == ms}
        flagged = Counter(r["patient"] for r in queue if r["ref" + ms] not in ("S", "Q"))
        if (
            set(flagged) - set(fp)
            or sum(flagged.values()) != report["groups"]["pooled"][ms]["queue"]["flagged_fp"]
        ):
            raise ValueError("Inconsistent review queue")
        groups[ms] = dict(pooled=capture(sorted(fp), fp, flagged))
        for label, has_s in (("no_reference_s", False), ("reference_s", True)):
            keys = sorted(k for k in fp if (counts[k, ms][0] > 0) == has_s)
            groups[ms][label] = capture(keys, fp, flagged)
    files = [RESULT, Path("scripts/s_review_sensitivity.py")]
    save(
        REPORT / "s-review-sensitivity.json",
        dict(sources={p.as_posix(): digest(p) for p in files}, seed=42, draws=20000, groups=groups),
    )


if __name__ == "__main__":
    run()
