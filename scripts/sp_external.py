"""Build the derived candidate graphs for untouched LTAFDB prefixes."""

from hashlib import sha256
import json
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import wfdb

from scripts.ds_external import prepare
from scripts.rs_study import load
from scripts.sp_fetch import FILE, DIRECTORY, remaining
from scripts.tcp_external import models
from scripts.verify_assets import digest
from src.research import REPORT, save


def main():
    source = json.loads(FILE.read_text())
    expected = remaining()
    if source.keys() != expected.keys():
        raise ValueError("Unexpected patient set")
    bundle, nets = models(), load()[1]
    records, arrays = {}, {}
    for key, hashes in source.items():
        for ext in ("hea", "atr", "dat"):
            path = DIRECTORY / f"{key}.{ext}"
            check = hashes["prefix" if ext == "dat" else ext]
            if hashes[ext] != expected[key][ext] or sha256(path.read_bytes()).hexdigest() != check:
                raise ValueError("Changed source")
        name = str(DIRECTORY / key)
        end = 1800 * 128
        sig = wfdb.rdrecord(name, sampto=end)
        if sig.fs != 128 or sig.p_signal.shape != (end, 2):
            raise ValueError("Unexpected signal")
        ann = wfdb.rdann(name, "atr", sampto=end - 1)
        meta, g = prepare(sig.p_signal, sig.fs, ann, bundle, nets)
        records[key] = meta
        arrays.update({key + "_" + k: v for k, v in g.items()})
        print(key, meta["events"], flush=True)
    file = REPORT / "sp-ltafdb.npz"
    np.savez_compressed(file, **arrays)
    save(
        REPORT / "sp-ltafdb.json",
        dict(source=digest(FILE), sha256=sha256(file.read_bytes()).hexdigest(), records=records),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
