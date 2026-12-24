"""Prepare unlabeled long-term waveforms in disjoint blocks before scoring."""

import argparse
import hashlib
from pathlib import Path
import tempfile
import time
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.train_v3 import fast_filtfilt_sos
from scripts.verify_assets import verify
from src import features_v3, pipeline, portable, batch
from src.datasets import spec
from src.p_region import recording
from src.r_verify import evidence
from src.research import RUN


def blocks(length, fs):
    n = max(1, int(np.ceil(length / (3600 * fs))))
    edges = np.linspace(0, length, n + 1, dtype=int)
    return list(zip(edges[:-1], edges[1:], strict=True))


def inputs(signal, model):
    main, det = pipeline._load_sos()
    xf = fast_filtfilt_sos(main, signal)
    peaks = np.asarray(portable.detect_rpeaks(xf, det, filter_fn=fast_filtfilt_sos), int)
    index = np.arange(1, len(peaks) - 1)
    index = index[(peaks[index] >= 90) & (peaks[index] + 110 <= len(xf))]
    if not len(index):
        raise ValueError("Block without classifiable beats")
    b = xf[peaks[index, None] + np.arange(-90, 110)]
    rr = np.column_stack((peaks[index] - peaks[index - 1], peaks[index + 1] - peaks[index]))
    x = features_v3.extract_recording_features_v3(b, rr)
    scores = batch.predict(model["model"], x)[:, :3] * model["decision_weights"][:3]
    x, b = x.astype("float32"), b.astype("float32")
    f, _ = recording(x, b)
    return dict(peaks=peaks, index=index, scores=scores, f=f, z=evidence(x, b))


def prepare(wait):
    verify()
    cfg = spec("ltdb")
    model = pipeline.load_model()
    root = Path(cfg["path"])
    todo = list(cfg["records"])
    cache = Path(tempfile.mkdtemp(prefix="biovanta-ecg-"))
    RUN.mkdir(exist_ok=True)
    (RUN / "r-cache.txt").write_text(str(cache), encoding="utf-8")
    print("Local signal cache", cache, flush=True)
    deadline = time.monotonic() + wait
    while todo:
        key = next(
            (k for k in todo if all((root / (k + ext)).is_file() for ext in (".dat", ".hea"))), None
        )
        if key is None:
            if time.monotonic() > deadline:
                raise TimeoutError(todo)
            time.sleep(2)
            continue
        for ext in (".dat", ".hea"):
            if hashlib.sha256((root / (key + ext)).read_bytes()).hexdigest() != cfg["sha256"][key + ext]:
                raise ValueError("Invalid signal hash")
        h = wfdb.rdheader(str(root / key))
        if h.fs != cfg["fs"]:
            raise ValueError("Unexpected rate")
        parts = blocks(h.sig_len, h.fs)
        for i, (start, end) in enumerate(parts):
            r = wfdb.rdrecord(
                str(root / key), sampfrom=int(start), sampto=int(end), channels=[0], physical=False
            )
            # Fixed ADC scale for this uncalibrated source. Preserve raw polarity.
            signal = portable.sanitize_signal(r.d_signal[:, 0].astype(float) / 200.0, r.fs)
            values = inputs(portable.to_360hz(signal, r.fs), model)
            np.savez(cache / f"{key}-{i}.npz", start=start, end=end, **values)
        print(key, len(parts), "blocks", flush=True)
        todo.remove(key)
    (cache / "complete").write_text("ltdb", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", type=int, default=0)
    with threadpool_limits(2):
        prepare(parser.parse_args().wait)
