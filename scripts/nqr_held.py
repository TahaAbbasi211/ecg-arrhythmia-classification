"""Restore held-out inputs only after freezing the native ventricular detector."""

from concurrent.futures import ProcessPoolExecutor
import json
from scripts.cpt_cache import build
from scripts.dro_report import read
from scripts.nqr_train import sources, FILE, select

if __name__ == "__main__":
    data = select()
    if data != json.loads(FILE.read_text()) or read("nqr-frozen")["sources"] != sources():
        raise ValueError("Frozen experiment changed")
    with ProcessPoolExecutor(3) as pool:
        for i, k in enumerate(pool.map(build, data["records"].items()), 1):
            print(i, k, flush=True)
