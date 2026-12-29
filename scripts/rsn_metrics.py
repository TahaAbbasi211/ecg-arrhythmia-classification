"""Re-match every grid independently, including missed and unclassified events."""

import numpy as np
import wfdb
from scripts.cpa_data import ROOT, relative
from scripts.evaluate_ds2 import match_peaks_1to1
from scripts.pv_base import events
from scripts.qv_freeze import annotated
from scripts.vft_metrics import summary


def reference(k):
    path = str(ROOT / relative(k))
    ann = wfdb.rdann(path, "atr")
    ids = np.flatnonzero(np.asarray(ann.symbol) != "+")
    labels = np.array(["NSVFQ".index(ann.symbol[i]) for i in ids], int)
    times = np.rint(ann.sample[ids] * 360 / wfdb.rdheader(path).fs).astype(int)
    return times, labels


def align(p, times, labels, tolerance):
    y = np.full(len(p), 5, int)
    for i, j in match_peaks_1to1(times, p, tolerance=tolerance):
        y[i] = labels[j]
    return y


def measure(p, times, labels, tolerance, pred=None):
    if (np.diff(p) <= 0).any():
        raise ValueError("Timeline must be strictly increasing")
    y = align(p, times, labels, tolerance)
    counts = np.bincount(y, minlength=6)
    valid = (y != 5) | annotated(p, times)
    result = dict(matches=counts[:5], unmatched=counts[5], outside=(~valid).sum())
    if pred is not None:
        missed = np.bincount(labels, minlength=5)[:4] - counts[:4]
        result["cm"] = events(y[valid], pred[valid], missed)
    return result


def pooled(rows):
    counts = np.sum([r["matches"] for r in rows], axis=0)
    unmatched = sum(r["unmatched"] for r in rows)
    outside = sum(r["outside"] for r in rows)
    result = dict(matches=counts, unmatched=unmatched, outside=outside, covered_fp=unmatched - outside)
    if "cm" in rows[0]:
        cm = np.sum([r["cm"] for r in rows], axis=0)
        result.update(cm=cm, **summary(cm))
    return result
