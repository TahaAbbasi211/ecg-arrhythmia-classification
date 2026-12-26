"""Build synchronized auxiliary windows on the frozen detector grid."""

from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.mlf_data import ROOT
from scripts.ns_train import data
from scripts.s_data import detector_inputs
from scripts.train_v3 import fast_filtfilt_sos
from src import portable, pipeline
from src.datasets import spec, acquire
from src.research import RUN


def raw(signal, fs):
    return portable.to_360hz(portable.sanitize_signal(signal, fs), fs)


def secondary(signal, fs, centers):
    main, _ = pipeline._load_sos()
    filtered = fast_filtfilt_sos(main, raw(signal, fs))
    if (centers < 90).any() or (centers + 110 > len(filtered)).any():
        raise ValueError("Second lead is too short")
    return filtered[centers[:, None] + np.arange(-90, 110)].astype(np.float32)


def leads(db, key):
    path = str(Path(spec(db)["path"]) / key)
    header = wfdb.rdheader(path)
    if db == "incartdb":
        pair = [header.sig_name.index(k) for k in ("II", "V1")]
    elif db == "mitdb":
        i = header.sig_name.index("MLII")
        pair = [i, 1 - i]
    else:
        pair = [0, 1]
    record = wfdb.rdrecord(path)
    return record.p_signal[:, pair], record.fs


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    d = data()
    for db in ("mitdb", "incartdb"):
        acquire(db, offline=True)
    with np.load(RUN / "p-development.npz") as f:
        first = f["b"]
    second = np.empty_like(first)
    for i, key in enumerate(d["records"]):
        db = d["subjects"][i].split("-")[0]
        signal, fs = leads(db, key)
        _, centers, beats = detector_inputs(raw(signal[:, 0], fs))
        m = d["rec"] == i
        np.testing.assert_array_equal(beats.astype(np.float32), first[m])
        second[m] = secondary(signal[:, 1], fs, centers)
        if i % 10 == 0:
            print(i, key, flush=True)
    np.save(ROOT / "development.npy", second)
    print("Aligned", len(second), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        prepare()
