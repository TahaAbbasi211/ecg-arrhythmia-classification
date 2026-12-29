"""Reserve all remaining complete hours from held-out local long recordings."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import wfdb
from scripts.dro_report import read
from scripts.piv_extra import FIRST, SECOND, FILE as THIRD, records
from scripts.pv_base import CACHE
from scripts.s_data import references
from src.datasets import spec
from src.pipeline import AAMI_MAP
from src.research import save

FILE = Path("configs/pbd-hours.json")


def cache(d, k):
    return CACHE / f"pbd-hour-{d}-{k}.npz"


def select():
    cfg = read("piv-frozen")["protocol"]
    past = [json.loads(path.read_text()) for path in (FIRST, SECOND, THIRD)]
    rows = {}
    for db, k in records():
        if db == "edb":
            continue
        name = ("af-" if db == "ltafdb" else "ltdb-") + k
        if name in cfg["fit"] + cfg["score"]:
            continue
        source = spec(db)
        path = Path(source["path"]) / k
        for ext in (".hea", ".atr", ".dat"):
            f = path.with_suffix(ext)
            if sha256(f.read_bytes()).hexdigest() != source["sha256"][f.name]:
                raise ValueError(f"Changed input {f}")
        header = wfdb.rdheader(str(path))
        size = 3600 * int(header.fs)
        exclude = {p[db + "-" + k]["start"] for p in past}
        for hour in range(6, header.sig_len // size):
            start = hour * size
            if start not in exclude:
                rows[db + "-" + k + "-" + str(hour)] = dict(
                    db=db, key=k, person=name, start=start, size=size
                )
    return rows


def build(item):
    import torch
    from threadpoolctl import threadpool_limits
    from scripts.cpr_cache import residual
    from scripts.mst_signal import prepare
    from scripts.piv_cache import prepare as previous
    from scripts.mar_freeze import settings

    torch.set_num_threads(1)
    key, r = item
    db = r["db"]
    path = str(Path(spec(db)["path"]) / r["key"])
    start = r["start"]
    end = start + r["size"]
    data = wfdb.rdrecord(path, sampfrom=start, sampto=end, channels=[0, 1], physical=db != "ltdb")
    signal = data.d_signal.astype(float) / 200 if db == "ltdb" else data.p_signal
    with threadpool_limits(1):
        grid = prepare(signal, data.fs)
        a = residual(*(grid[n] for n in ("prior", "keep", "idx", "x", "w")))
        a["keep"] = grid["keep"]
        values = previous(a, r["person"], settings()[0])
    ann = wfdb.rdann(path, "atr", sampfrom=start, sampto=end - 1)
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP], int)
    times = np.rint((ann.sample[ids] - start) * 360 / data.fs).astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    y, _ = references(grid["p"], times, labels)
    np.savez_compressed(
        cache("reserved", key), p=grid["p"], base=grid["base"], **values, y=y, times=times, labels=labels
    )
    print(key, flush=True)


if __name__ == "__main__":
    sample = select()
    if FILE.exists() and sample != json.loads(FILE.read_text()):
        raise ValueError("Changed temporal sample")
    save(FILE, sample)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build, sample.items()))
