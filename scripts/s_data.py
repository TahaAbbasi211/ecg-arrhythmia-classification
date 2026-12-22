"""Offline detected-beat features and reference accounting for paired S experiments."""

from pathlib import Path

import numpy as np
import wfdb
from threadpoolctl import threadpool_limits

from scripts.evaluate_ds2 import match_peaks_1to1
from scripts.train_v3 import DS1, fast_filtfilt_sos
from src import features_v3, pipeline, portable
from src.datasets import spec, validate
from src.research import CFG, RUN, development

UNMATCHED = 5


def detected(db, key, *, windows=False):
    path = str(Path(spec(db)["path"]) / str(key))
    record = wfdb.rdrecord(path, channels=[1]) if db == "incartdb" else wfdb.rdrecord(path)
    if db == "incartdb" and (record.sig_name != ["II"] or record.fs != 257):
        raise ValueError(f"Unexpected INCART lead or sampling rate in {key}")
    ann = wfdb.rdann(path, "atr")
    lead = record.sig_name.index("MLII") if db == "mitdb" else 0
    signal = portable.to_360hz(portable.sanitize_signal(record.p_signal[:, lead], record.fs), record.fs)
    idx = [i for i, s in enumerate(ann.symbol) if s in pipeline.AAMI_MAP]
    a = np.rint(ann.sample[idx] * 360.0 / record.fs).astype(int)
    labels = np.array(["NSVFQ".index(pipeline.AAMI_MAP[ann.symbol[i]]) for i in idx])
    return extract(signal, a, labels, windows=windows)


def extract(signal, a, labels, *, windows=False):
    """Run the detector independently on a single 360 Hz segment."""
    x, centers, beats = detector_inputs(signal)
    y, missed = references(centers, a, labels)
    if windows:
        return x, y, missed, beats
    return x, y, missed


def detector_inputs(signal):
    main, det = pipeline._load_sos()
    filtered = fast_filtfilt_sos(main, signal)
    peaks = np.asarray(portable.detect_rpeaks(filtered, det, filter_fn=fast_filtfilt_sos), dtype=int)
    centers = peaks[1:-1]
    valid = (centers >= pipeline.PRE) & (centers + pipeline.POST <= len(filtered))
    centers = centers[valid]
    rr = np.column_stack((np.diff(peaks)[:-1], np.diff(peaks)[1:]))[valid]
    beats = filtered[centers[:, None] + np.arange(-pipeline.PRE, pipeline.POST)]
    x = features_v3.extract_recording_features_v3(beats, rr)
    return x, centers, beats


def references(centers, a, labels):
    y = np.full(len(centers), UNMATCHED)
    for i, j in match_peaks_1to1(a, centers, CFG["tolerance"]):
        y[i] = labels[j]
    missed = np.bincount(labels, minlength=5)[:4] - np.bincount(y, minlength=6)[:4]
    return y, missed


def prepare():
    validate("mitdb")
    x, y, g, *_ = development()
    rows = [detected("mitdb", key) for key in DS1]
    RUN.mkdir(exist_ok=True)
    np.savez(
        RUN / "s-development.npz",
        x=x,
        y=y,
        g=g,
        dx=np.vstack([r[0] for r in rows]),
        dy=np.concatenate([r[1] for r in rows]),
        dg=np.repeat(DS1, [len(r[1]) for r in rows]),
        missed=np.stack([r[2] for r in rows]),
    )


if __name__ == "__main__":
    with threadpool_limits(2):
        prepare()
