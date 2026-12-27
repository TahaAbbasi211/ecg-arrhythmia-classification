"""Prepare the next AF window for the revised, rhythm-protected rule."""

from concurrent.futures import ProcessPoolExecutor
from scripts.br_cache import prepare
from scripts.qv_cache import keys
from scripts.qv_temporal import CHECK

if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(prepare, [(CHECK.name, k) for k in keys(CHECK.name)]))
