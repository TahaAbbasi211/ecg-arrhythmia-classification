"""Compare archived patient prototypes and select exact peaks for a separate raw ECG audit."""

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts import s_context_crossfit as rotations
from scripts.s_context_cases import DENSITY, OUTPUT as CASES, TARGETS
from scripts.s_context_report import config
from scripts.s_review_report import bundle
from scripts.s_review_train import cohort, dataset
from scripts.verify_assets import digest
from src.cld import MORPH
from src.research import REPORT, save
from src.s_review import FIELDS

BANK = REPORT / "cld-frozen.json"
OUTPUT = REPORT / "s-pre-qrs.json"
PEAKS = REPORT / "s-pre-qrs-peaks.csv"
CONFIGS = {
    **dict.fromkeys(TARGETS, "ncv-confirmation"),
    "p00837": "apv-native",
    "p08334": "cpt-replication",
    "p10886": "nqr",
}


def records():
    return {
        k: json.loads(Path(f"configs/{name}.json").read_text())["records"][k]
        for k, name in CONFIGS.items()
    }


def checked(path):
    data = json.loads(path.read_text())
    if any(digest(Path(p)) != sha for p, sha in data["sources"].items()):
        raise ValueError(f"Stale inputs to {path}")
    return data


def profiles(bank, rows):
    """Undo linear CLD scaling, then give each patient a single vote."""
    owners = np.asarray(bank["owners"])
    z = np.asarray(bank["centers"], float)
    if z.shape != (len(owners), len(MORPH)) or not np.isfinite(z).all():
        raise ValueError("Invalid CLD control bank")
    # src.cld.embedding stores pre-QRS residual / 0.04 and QRS correlation / 0.30.
    values = z[:, [MORPH.index("pre"), MORPH.index("shape")]] * [0.04, 0.30]
    result = {}
    for k in sorted(set(owners.tolist())):
        labels = Counter(
            r["ref100"] for r in rows[k] if r["ref100"] == r["ref150"] and r["ref100"] in ("N", "S")
        )
        if not labels:
            raise ValueError("Missing stable N/S calls")
        points = values[owners == k]
        pre, qrs = np.median(points, axis=0)
        result[k] = dict(
            group=next(iter(labels)) if len(labels) == 1 else "mixed",
            stable=dict(labels),
            pre=float(pre),
            qrs=float(qrs),
            centers=points.tolist(),
        )
    return result


def compare(patients, minimum=1, exclude=()):
    """Measure how often S-only donors have larger residuals than N-only donors."""
    groups = {}
    for label in ("N", "S"):
        groups[label] = np.array(
            [
                [r["pre"], 1 - r["qrs"]]
                for k, r in patients.items()
                if k not in exclude and r["group"] == label and r["stable"][label] >= minimum
            ]
        )
        if not len(groups[label]):
            raise ValueError("Empty donor group")
    n, s = groups.values()
    # Resample patients within each group. Use the same draws for both measures.
    rng = np.random.default_rng(42)

    def weights(size):
        return rng.multinomial(size, np.full(size, 1 / size), size=5000)

    a, b = weights(len(s)), weights(len(n))
    result = dict(patients={k: len(v) for k, v in groups.items()})
    for j, field in enumerate(("pre", "one_minus_qrs")):
        delta = s[:, j, None] - n[None, :, j]
        wins = (delta > 0) + 0.5 * (delta == 0)
        samples = ((a @ wins) * b).sum(1) / wins.size
        result[field] = dict(
            median={k: float(np.median(v[:, j])) for k, v in groups.items()},
            probability=round(float(wins.mean()), 5),
            interval=np.quantile(samples, [0.025, 0.975]).round(5).tolist(),
        )
    return result


def select(keys, rows, cases):
    """Rebuild the two held-fold queues and locate all dense stable S controls."""
    x, refs, owner, peaks = dataset(keys, rows)
    blocks = rotations.folds(keys)
    selected = {}
    for k in TARGETS:
        case = cases["targets"][k]
        fold = case["fold"]
        if k not in blocks[fold]:
            raise ValueError("Wrong target fold")
        cal = np.isin(owner, blocks[(fold + 1) % 5])
        train = ~(cal | np.isin(owner, blocks[fold]))
        test = owner == k
        model = rotations.fit(x[train], refs[train], owner[train])
        masks, rule, _ = rotations.predict(model, (x[cal], refs[cal], owner[cal]), x[test])
        moved = masks["original"] & ~masks["first"] & (refs[test] == "N").all(1)
        events = peaks[test][moved]
        if (
            rule != case["rule"]
            or len(events) != case["deferred_n"]["calls"]
            or events[[0, -1]].tolist() != case["first_and_last_peak_360hz"]
        ):
            raise ValueError("Target selection changed")
        selected[k] = events
    dense = (refs == "S").all(1) & (x[:, FIELDS.index("nearby")] >= DENSITY)
    if set(owner[dense]) != set(CONFIGS) - set(TARGETS) or dense.sum() != 61:
        raise ValueError("Dense comparison sample changed")
    for k in sorted(set(CONFIGS) - set(TARGETS)):
        selected[k] = peaks[dense & (owner == k)]
    return selected


def run():
    config()
    bundle()
    checked(rotations.OUTPUT)
    cases = checked(CASES)
    keys, _, rows = cohort("development")
    patients = profiles(checked(BANK)["bank"]["control"], rows)
    peaks = select(keys, rows, cases)
    manifest = records()
    groups = dict(
        all=compare(patients),
        without_targets=compare(patients, exclude=TARGETS),
        at_least_five=compare(patients, minimum=5),
    )
    with PEAKS.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["patient", "peak_360hz", "reference"])
        for k, events in peaks.items():
            writer.writerows((k, p, "N" if k in TARGETS else "S") for p in events)
    files = [
        BANK,
        CASES,
        REPORT / "cld-events.csv",
        Path("scripts/s_pre_qrs.py"),
        Path("scripts/s_pre_qrs_replay.py"),
        Path("src/spv_features.py"),
        PEAKS,
        *[Path(f"configs/{name}.json") for name in sorted(set(CONFIGS.values()))],
    ]
    save(
        OUTPUT,
        dict(
            sources={p.as_posix(): digest(p) for p in files},
            donors=dict(Counter(r["group"] for r in patients.values())),
            comparisons=groups,
            recordings={
                k: dict(segment=manifest[k]["segment"], selected=len(events), **patients[k])
                for k, events in peaks.items()
            },
        ),
    )
    print(groups)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
