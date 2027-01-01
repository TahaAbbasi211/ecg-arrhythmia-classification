"""Locate the stage where each missed V was retained or recovered, at both tolerances."""

from collections import defaultdict, Counter
import csv
import numpy as np
from scripts.lqr_cache import read, REPORT
from scripts.lqr_review import features, bundle
from scripts.rsn_metrics import match_peaks_1to1
from src.lqr_policy import decide, ROUTES


def explain(k, rows):
    data = read(k)
    peaks, x = features(data["peaks"], data["x"], data["d"], k)
    modes, _ = bundle()
    decisions = [decide(x, policy) for policy in modes.values()]
    index = {t: i for i, t in enumerate(peaks)}
    timeline = np.sort(np.r_[data["p"], peaks[x[:, 0] == 5]])
    for ms, tol in (("100", 36), ("150", 54)):
        match = {
            data["t"][j]: index[timeline[i]]
            for i, j in match_peaks_1to1(data["t"], timeline, tolerance=tol)
            if timeline[i] in index
        }
        for e in rows:
            if e["tolerance_ms"] != ms:
                continue
            t = int(e["reference_360hz"])
            i = match.get(t)
            result = "immutable_s" if e["previous"] == "S" else "no_candidate"
            details = [""] * 5
            if i is not None:
                details[:2] = [int(peaks[i]), float(x[i, 3])]
                r = decisions[0]["route"][i]
                result = "ineligible"
                if r >= 0:
                    details[2:] = [ROUTES[r], *(float(d["margin"][i]) for d in decisions)]
                    result = "abstained"
                    if any(d["active"][i] for d in decisions):
                        result = "recovered"
            if (result == "recovered") != (e["combined"] == "V"):
                raise ValueError(f"Recovery mismatch for {k} at {t}")
            yield [e["sample"], k, ms, t, e["previous"], result, *details]


if __name__ == "__main__":
    by_patient = defaultdict(list)
    with (REPORT / "lqr-misses.csv").open() as stream:
        for row in csv.DictReader(stream):
            by_patient[row["patient"]].append(row)
    summary = Counter()
    with (REPORT / "lqr-stages.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            "sample patient tolerance_ms reference_360hz previous status peak_360hz gain_ratio route local_margin transfer_margin".split()
        )
        for k, rows in by_patient.items():
            for event in explain(k, rows):
                writer.writerow(event)
                if event[2] == "100":
                    summary[event[0], event[5]] += 1
    print(summary)
