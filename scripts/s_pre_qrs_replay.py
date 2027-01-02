"""Research only. Compare archived peaks with independent local reference-N templates."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
import wfdb

from scripts import s_pre_qrs as audit
from scripts.cpa_data import ROOT, fetch
from src.arr import unit
from src.portable import sanitize_signal
from src.spv_features import windows


def load(record, root):
    stem = root / record["segment"]
    if not stem.with_suffix(".hea").is_file():
        stem = root / stem.name
    for ext in ("hea", "dat", "atr"):
        path = stem.with_suffix("." + ext)
        if sha256(path.read_bytes()).hexdigest() != record["hashes"][ext]:
            raise ValueError(f"Incorrect checksum for {path.name}")
    raw = wfdb.read_record(stem, layout="uniform")
    if raw.fs != 250 or raw.n_sig != 1:
        raise ValueError("Expected single-lead Icentia at 250 Hz")
    ann = wfdb.read_annotations(stem, annotator="atr")
    keep = np.asarray(ann.symbol) != "+"
    return (
        sanitize_signal(raw.p_signal[:, 0], raw.fs),
        np.rint(ann.sample[keep] * 360 / 250).astype(int),
        np.asarray(ann.symbol)[keep],
    )


def nearest_distance(p, grid):
    index = np.searchsorted(grid, p)
    return np.minimum(
        abs(p - grid[np.maximum(index - 1, 0)]), abs(p - grid[np.minimum(index, len(grid) - 1)])
    )


def evidence(signal, t, y, peaks, reference, all_calls):
    """Align the queries and local N beats using the same slope-energy estimate."""
    if (
        signal.ndim != 1
        or not np.isfinite(signal).all()
        or len(signal) < 250
        or t.shape != y.shape
        or reference not in ("N", "S")
        or any(
            p.ndim != 1
            or not len(p)
            or p.dtype.kind != "i"
            or p[0] < 0
            or (np.diff(p) <= 0).any()
            or p[-1] * 250 / 360 >= len(signal) + 1
            for p in (t, peaks, all_calls)
        )
        or not np.isin(peaks, all_calls).all()
    ):
        raise ValueError("Invalid signal or peak grid")
    matched = t[y == reference]
    if not len(matched) or (nearest_distance(peaks, matched) > 36).any():
        raise ValueError("Archived peaks lack the expected reference within 100 ms")
    # Keep every retained S call out of the anchor pool, including all target N matches.
    rr = np.diff(t, prepend=t[0]) / 360
    typical = median_filter(rr, size=51, mode="nearest").clip(0.35, 1.8)
    anchors = (y == "N") & (nearest_distance(t, all_calls) > 54) & (abs(rr / typical - 1) < 0.25)
    p = np.r_[t[anchors], peaks]
    w, safe, shift = windows(signal, 250, p)
    w = w[np.arange(len(p))[:, None], 76 + shift[:, None] + np.arange(-54, 23)]
    amp = np.ptp(w[:, 32:], axis=1)
    noise = np.median(abs(np.diff(w[:, :20], axis=1)), axis=1) / amp.clip(1e-6)
    safe &= (amp > 1e-5) & (noise < 0.08)
    pool = np.flatnonzero(safe[: anchors.sum()])
    for i in range(len(p) - len(peaks), len(p)):
        near = pool[abs(p[pool] - p[i]) <= 120 * 360]
        mid = np.searchsorted(p[near], p[i])
        near = near[max(0, mid - 32) : mid + 32]
        status = "ok" if safe[i] else "invalid_window"
        if status == "ok" and len(near) < 20:
            status = "insufficient_anchors"
        pre = qrs = None
        if status == "ok":
            template = np.median(w[near], axis=0)
            if np.ptp(template[32:]) <= 1e-5:
                status = "flat_template"
            else:
                diff = w[i] / amp[i] - template / np.median(amp[near])
                pre = float(np.std(diff[:32]))
                qrs = float(unit(w[i, 32:]) @ unit(template[32:]))
        yield (int(p[i]), reference, status, len(near), pre, qrs)


def run(output, root=ROOT, download=False):
    report = audit.checked(audit.OUTPUT)
    _, _, calls = audit.cohort("development")
    with audit.PEAKS.open() as stream:
        selected = list(csv.DictReader(stream))
    data = []
    for k, record in audit.records().items():
        if download:
            for ext, h in record["hashes"].items():
                fetch(record["segment"] + "." + ext, h)
        peaks = np.array([int(r["peak_360hz"]) for r in selected if r["patient"] == k])
        if len(peaks) != report["recordings"][k]["selected"]:
            raise ValueError("Incomplete peak list")
        label = "N" if k in audit.TARGETS else "S"
        all_calls = np.array([int(r["peak_360hz"]) for r in calls[k]])
        rows = list(evidence(*load(record, root), peaks, label, all_calls))
        valid = [row[4] for row in rows if row[2] == "ok"]
        print(
            k,
            len(valid),
            "of",
            len(rows),
            "median pre-QRS residual",
            np.median(valid) if valid else None,
        )
        data.extend((k, *row) for row in rows)
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["patient", "peak_360hz", "reference", "status", "anchors", "pre_residual", "qrs_fit"]
        )
        writer.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--root", type=Path, default=ROOT, help="Directory of flat or nested WFDB files")
    source.add_argument("--download", action="store_true", help="Fetch the five checksum-pinned records")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.output, args.root, args.download)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
