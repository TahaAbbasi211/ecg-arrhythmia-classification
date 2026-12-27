"""Create independent 30-minute Long Term AF workload controls on the unchanged comparator."""

import json
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import wfdb

from scripts.mlf_freeze import events
from scripts.rs_fetch import FILE_NEW, used, DIRECTORY
from scripts.s_data import references
from scripts.tcp_external import models
from scripts.vft_review import compare
from src.pipeline import AAMI_MAP, analyze_portable, load_model
from src.research import RUN


def prepare():
    records = json.loads(FILE_NEW.read_text())
    if len(records) != 16 or set(records) & used():
        raise ValueError("Invalid controls")
    parents, dual, group, *_ = models()
    out = RUN / "mt" / "ltafdb"
    out.mkdir(exist_ok=True, parents=True)
    for k, files in records.items():
        path = DIRECTORY / k
        for ext, expected in (("dat", files["prefix"]), ("atr", files["atr"]), ("hea", files["hea"])):
            if sha256(path.with_suffix("." + ext).read_bytes()).hexdigest() != expected:
                raise ValueError("Changed external source")
        header = wfdb.rdheader(str(path))
        if header.fs != 128 or header.fmt != ["16", "16"]:
            raise ValueError("Unexpected signal format")
        end = int(1800 * header.fs)
        a, b2 = wfdb.rdrecord(str(path), sampto=end).p_signal.T
        rows = compare(a, header.fs, *parents, (b2, dual), group, metric_review=True)
        base = np.array([6 if r[-1] == "REVIEW" else "NSVFX".index(r[-1]) for r in rows], int)
        signals = analyze_portable(a, header.fs, load_model())
        peaks = signals["peaks"]
        np.testing.assert_array_equal(peaks, [r[0] for r in rows])
        b = signals["signal"][peaks[:, None] + np.arange(-90, 110)].astype("f")
        x = signals["features"].astype("f")
        ann = wfdb.rdann(str(path), "atr")
        ids = [i for i, s in enumerate(ann.symbol) if s in AAMI_MAP and ann.sample[i] < end]
        labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
        y, missed = references(peaks, np.rint(ann.sample[ids] * 360.0 / header.fs).astype(int), labels)
        cm = events(y, base, missed)
        np.savez(out / (k + ".npz"), b=b, x=x, segment=np.zeros(len(y), int), base=base, y=y, cm=cm)
        print(k, len(y), cm[3].sum(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        prepare()
