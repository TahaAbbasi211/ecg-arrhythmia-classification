"""Reserve all remaining unscored later recordings and cache upstream calls."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from scripts.apv_native import LATER, build
from scripts.dro_report import read
from src.research import save

FILE = Path("configs/cpt-native.json")


def reserve():
    data = json.loads(LATER.read_text())
    used = set().union(*read("bcm-results")["records"].values())
    used.update(read("ibv-followup")["records"])
    for bank in ("lav-bank", "ibv-bank"):
        used.update(read(bank)["patient"])
    records = {k: r for k, r in data["records"].items() if k not in used}
    if not records or any(data["yield"][k]["sparse"] for k in records):
        raise ValueError("Invalid native holdout")
    return dict(records=records)


if __name__ == "__main__":
    data = reserve()
    save(FILE, data)
    with ProcessPoolExecutor(4) as pool:
        for i, k in enumerate(pool.map(build, data["records"].items()), 1):
            print(i, k, flush=True)
