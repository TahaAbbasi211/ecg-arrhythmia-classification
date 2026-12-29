"""Audit sparse detection and native reference matches separately from classification."""

from pathlib import Path
from hashlib import sha256
import numpy as np
import wfdb
from scripts.cpa_data import ROOT, relative, manifest
from scripts.cpa_repeat import manifest as repeat
from scripts.cpa_cache import cache
from scripts.dro_report import read
from scripts.lsb_mgh import ROOT as MGH
from scripts.s_data import references
from scripts.train_v3 import fast_filtfilt_sos
from scripts.verify_assets import digest
from src import pipeline, portable
from src.datasets import spec
from src.research import REPORT, save


def centers(signal, fs):
    main, det = pipeline._load_sos()
    z = portable.to_360hz(signal, fs)
    filtered = fast_filtfilt_sos(main, z)
    p = np.asarray(portable.detect_rpeaks(filtered, det, filter_fn=fast_filtfilt_sos), int)[1:-1]
    return p[(p >= pipeline.PRE) & (p + pipeline.POST <= len(z))]


def quality(key, r):
    path = ROOT / relative(key)
    for ext, h in r["hashes"].items():
        if sha256(path.with_suffix("." + ext).read_bytes()).hexdigest() != h:
            raise ValueError("Changed Icentia source")
    data = wfdb.rdrecord(str(path))
    with np.load(cache("icentia", key)) as f:
        p, times, labels = f["p"], f["times"], f["labels"]
    if len(p) * 60 * data.fs >= 10 * data.sig_len:
        return None
    signal = portable.sanitize_signal(data.p_signal[:, 0], data.fs)
    np.testing.assert_array_equal(p, centers(signal, data.fs))
    low, mid, high = np.quantile(signal, [0.02, 0.5, 0.98])
    width = 4 * (high - low)
    clipped = np.clip(signal, mid - width, mid + width)

    def counts(peaks):
        y, _ = references(peaks, times, labels)
        return np.bincount(y, minlength=6)

    return dict(
        raw=counts(p),
        clipped=counts(centers(clipped, data.fs)),
        changed_samples=int((clipped != signal).sum()),
        reference=np.bincount(labels, minlength=5),
    )


def native():
    result = {}
    decisions = read("cpa-summary")["decisions"]
    for key, path, ext, fs in (
        ("svdb/852", Path(spec("svdb")["path"]) / "852", "atr", 128),
        ("mghdb/mgh237", MGH / "mgh237", "ari", 360),
    ):
        ann = wfdb.rdann(str(path), ext)
        rows = []
        for r in decisions[key]:
            if r["route"] not in (1, 2):
                continue
            peak = r["peak"]
            ids = np.flatnonzero(np.abs(ann.sample / fs - peak / 360) <= 0.10)
            if len(ids) != 1 or ann.symbol[ids[0]] != "S":
                raise ValueError("Ambiguous native reference")
            pos = int(ann.sample[ids[0]])
            rows.append(
                dict(
                    peak=peak,
                    reference=pos,
                    fs=fs,
                    symbol=ann.symbol[ids[0]],
                    offset_ms=1000 * (pos / fs - peak / 360),
                )
            )
        result[key] = rows
    return result


if __name__ == "__main__":
    sparse = {}
    for k, r in {**manifest(), **repeat()}.items():
        checks = quality(k, r)
        if checks is not None:
            sparse[k] = checks
            print(k, checks["raw"], checks["clipped"])
    sources = [
        Path("scripts/cpa_quality.py"),
        REPORT / "cpa-summary.json",
        Path("configs/cpa.json"),
        Path("configs/cpa-repeat.json"),
    ]
    save(
        REPORT / "cpa-quality.json",
        dict(sparse=sparse, native=native(), sources={p.as_posix(): digest(p) for p in sources}),
    )
