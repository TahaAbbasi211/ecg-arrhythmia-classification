"""Extract frozen, label-free inputs from public Leipzig leads II and V1."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import wfdb
from scripts.cp_fetch import FILE, SOURCE, signal_file, checksum
from scripts.tcp_external import models, rank, embed, vft_review, sha
from src.portable import SignalError
from src.research import save

CACHE = SOURCE / "features"


def decode(file, h, end):
    if set(h.fmt) != {"24"} or file.stat().st_size != end * 3 * h.n_sig:
        raise ValueError("Invalid WFDB data")
    leads = [h.sig_name.index(s) for s in ("II", "V1")]
    raw = np.memmap(file, dtype=np.uint8, mode="r", shape=(end, h.n_sig, 3))
    out = np.empty((end, 2))
    for j, c in enumerate(leads):
        b = raw[:, c].astype(np.int32)
        d = b[:, 0] + (b[:, 1] << 8) + (b[:, 2] << 16)
        d = (d ^ 0x800000) - 0x800000
        out[:, j] = (d - h.baseline[c]) / h.adc_gain[c]
        out[d == -0x800000, j] = np.nan
    return out


def extract(k, row, bundle):
    parents, dual, group, nets, rank_models = bundle
    if checksum(signal_file(k)) != row["sha256"] or sha(SOURCE / (k + ".hea")) != row["files"]["hea"]:
        raise ValueError("Input drift")
    h = wfdb.rdheader(str(SOURCE / k))
    signal = decode(signal_file(k), h, row["end"])
    status = "ok"
    try:
        baseline = vft_review.compare(
            signal[:, 0], h.fs, *parents, (signal[:, 1], dual), group, export_inputs=True
        )
        if not len(baseline):
            raise SignalError("No detections")
        peaks, x, p, v = baseline
    except SignalError as exc:
        status = str(exc)
        peaks, p = np.empty(0, int), np.empty(0, int)
        x, v = np.empty((0, 278), np.float32), np.empty(0, bool)
    z = {key: embed(*model, x) for key, model in nets.items()}
    CACHE.mkdir(exist_ok=True, parents=True)
    file = CACHE / (k + ".npz")
    np.savez(file, peaks=peaks, x=x, p=p, valid=v, scores=rank(x, rank_models), **z)
    print(k, status, len(peaks), flush=True)
    return dict(status=status, sha256=sha(file), source=row["sha256"])


def prepare():
    rows = json.loads(FILE.read_text())
    bundle = models()
    index = {k: extract(k, row, bundle) for k, row in rows.items()}
    save(CACHE / "index.json", index)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        prepare()
