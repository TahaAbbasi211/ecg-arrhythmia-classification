"""Run the frozen predecessors and construct temporal graphs on LTSTDB."""

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.tg_ltstdb import DB, FILE, read_block
from scripts.tg_cache import cache
from scripts.pv_cache import cache_file
from scripts.pv_review import LABELS, template_audit
from scripts.s_data import references
from scripts.train_v3 import fast_filtfilt_sos
from src.peak_validation import extract
from src.pt_timing import features, revise
from src.beat_graph import graph


def batch(items):
    import torch
    from scripts.tcp_external import models
    from scripts.rs_full import segment

    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = models()
        for k, r in items:
            signal, fs, times, labels = read_block(k, r)
            p, x = extract(signal, fs, fast_filtfilt_sos)
            data, primary = segment(*signal.T, fs, bundle)
            np.testing.assert_array_equal(p, primary)
            base = data["base"]
            audit = template_audit(signal, fs, p, base, x, True, True, True)
            keep = np.array([a[-1] != "EXCLUDED" for a in audit], bool)
            parent = np.array(
                [
                    LABELS.index(a[-1]) if valid else b
                    for a, b, valid in zip(audit, base, keep, strict=True)
                ],
                int,
            )
            ids, z = features(signal, fs, p, base, parent, keep, fast_filtfilt_sos)
            prior = revise(parent, keep, ids, z)
            idx, nodes, clusters = graph(signal, fs, p, base, prior, keep, fast_filtfilt_sos)
            np.savez_compressed(
                cache(DB, k), p=p, keep=keep, prior=prior, idx=idx, x=nodes, clusters=clusters
            )
            y, _ = references(p, times, labels)
            np.savez_compressed(cache_file(DB, k), p=p, base=base, times=times, labels=labels, y=y)
            print(k, len(p), len(idx), flush=True)


if __name__ == "__main__":
    items = list(json.loads(FILE.read_text()).items())
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(batch, [items[i::4] for i in range(4)]))
