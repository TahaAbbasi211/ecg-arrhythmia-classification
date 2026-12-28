"""Cross-database control for the frozen rhythm and morphology thresholds."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scripts.br_cache import prepare
from scripts.qv_cache import european, prepare as template
from scripts.qv_temporal import Window, generate
from src.datasets import acquire, spec


def batch(ids):
    cfg = spec("edb")
    window = Window("edb", Path(cfg["path"]), Path("configs/edb.json"), 0, 1800 * cfg["fs"])
    generate(ids, window, european)
    for key in ids:
        template(("edb", key))
        prepare(("edb", key))


if __name__ == "__main__":
    acquire("edb", offline=True)
    records = spec("edb")["records"]
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(batch, [records[i::5] for i in range(5)]))
