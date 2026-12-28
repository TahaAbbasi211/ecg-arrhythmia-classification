"""Evaluate the next unused S-enriched LTSTDB blocks without changing the prior archive."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from pathlib import Path
from scripts.tg_ltstdb import FILE as FIRST, PREVIOUS, MORE, stage
from src.research import save
from scripts.gat_replication import FILE as SECOND

FILE = Path("configs/dig-ltstdb.json")
DB = "ltstdb_third"


def acquire():
    first = json.loads(FIRST.read_text())
    previous = json.loads(PREVIOUS.read_text())
    more = json.loads(MORE.read_text())
    for sample in (first, json.loads(SECOND.read_text())):
        for k, item in sample.items():
            more.setdefault(k, {})[str(item["start"])] = item["segment"]
    locked = json.loads(FILE.read_text()) if FILE.exists() else {}
    with ThreadPoolExecutor(6) as pool:
        tasks = {k: pool.submit(stage, k, previous, more, locked) for k in previous}
        rows = {k: task.result() for k, task in tasks.items()}
    if locked and rows != locked:
        raise ValueError("Changed replication sample")
    if len(rows) != 86 or any(str(r["start"]) in more[k] for k, r in rows.items()):
        raise ValueError("Expected distinct replication blocks")
    save(FILE, rows)
    return list(rows.items())


def batch(items):
    import torch
    import numpy as np
    from threadpoolctl import threadpool_limits
    from scripts.tg_ltstdb import read_block
    from scripts.pv_cache import cache_file
    from scripts.tg_cache import cache
    from scripts.pv_review import audit, timing_audit, LABELS
    from scripts.tcp_external import models
    from scripts.train_v3 import fast_filtfilt_sos
    from scripts.s_data import references
    from src.beat_graph import graph

    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = models()
        for k, r in items:
            signal, fs, times, labels = read_block(k, r)
            rows = list(timing_audit(signal, fs, list(audit(signal, fs, bundle, sv=True))))
            p = np.array([v[0] for v in rows], int)
            base = np.array([LABELS.index(v[1]) for v in rows], int)
            keep = np.array([v[-1] != "EXCLUDED" for v in rows], bool)
            prior = np.array(
                [LABELS.index(v[-1]) if keep[i] else base[i] for i, v in enumerate(rows)], int
            )
            idx, x, clusters = graph(signal, fs, p, base, prior, keep, fast_filtfilt_sos)
            np.savez_compressed(
                cache(DB, k), p=p, keep=keep, prior=prior, idx=idx, x=x, clusters=clusters
            )
            y, _ = references(p, times, labels)
            np.savez_compressed(cache_file(DB, k), p=p, base=base, times=times, labels=labels, y=y)
            print(k, len(p), len(idx), flush=True)


if __name__ == "__main__":
    items = acquire()
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(batch, [items[i::4] for i in range(4)]))
