"""Reserve all partial final hours from the six previously held long recordings."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import wfdb
from scripts.pbd_extra import FILE as HOURS
from scripts.tcr_cache import cache, model, group as original
from scripts.s_data import references
from src.datasets import spec
from src.pipeline import AAMI_MAP
from src.research import save
from src.tcr_context import residual

FILE = Path("configs/tcr-tail.json")


def group(item):
    return item[1] if item[0] == "tail" else original(item)


def tails():
    return [("tail", name) for name in json.loads(FILE.read_text())]


def select():
    result = {}
    for row in json.loads(HOURS.read_text()).values():
        db, k, name = row["db"], row["key"], row["person"]
        if name in result:
            continue
        cfg = spec(db)
        path = Path(cfg["path"]) / k
        for ext in (".hea", ".atr", ".dat"):
            f = path.with_suffix(ext)
            if sha256(f.read_bytes()).hexdigest() != cfg["sha256"][f.name]:
                raise ValueError(f"Changed input {f}")
        header = wfdb.rdheader(str(path))
        hour = int(3600 * header.fs)
        start = header.sig_len // hour * hour
        if start < header.sig_len:
            result[name] = dict(db=db, key=k, start=start, end=header.sig_len, fs=int(header.fs))
    return result


def grid(signal, fs, person):
    from scripts.cpr_cache import residual as transformer
    from scripts.mst_signal import prepare
    from scripts.piv_cache import prepare as remaining
    from scripts.pbd_cache import residual as candidates
    from scripts.mve_cache import model as previous
    from scripts.train_v3 import fast_filtfilt_sos
    from scripts.dro_report import read
    from src.mve_views import prepare as views

    inputs = prepare(signal, fs)
    a = transformer(*(inputs[k] for k in ("prior", "keep", "idx", "x", "w")))
    a["keep"] = inputs["keep"]
    a = remaining(a, person, read("cpr-frozen"))
    a["p"] = inputs["p"]
    row = candidates(a, person)
    common = {k: inputs[k] for k in ("p", "keep", "base")}
    row.update(common)
    final = views(row, person, previous(), lambda: (signal, fs), fast_filtfilt_sos)
    final.update(common)
    return dict(**residual(final, person, model()), **common)


def build(item):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    name, r = item
    path = str(Path(spec(r["db"])["path"]) / r["key"])
    start, end = r["start"], r["end"]
    digital = r["db"] == "ltdb"
    data = wfdb.rdrecord(path, sampfrom=start, sampto=end, channels=[0, 1], physical=not digital)
    signal = data.d_signal.astype(float) / 200 if digital else data.p_signal
    with threadpool_limits(1):
        a = grid(signal, data.fs, name)
    ann = wfdb.rdann(path, "atr", sampfrom=start, sampto=end - 1)
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP], int)
    times = np.rint((ann.sample[ids] - start) * 360 / data.fs).astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    y, _ = references(a["p"], times, labels)
    np.savez_compressed(cache("tail", name), **a, times=times, labels=labels, y=y)
    print(name, len(a["p"]), flush=True)


if __name__ == "__main__":
    sample = select()
    if FILE.exists() and sample != json.loads(FILE.read_text()):
        raise ValueError("Changed temporal test")
    save(FILE, sample)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build, sample.items()))
