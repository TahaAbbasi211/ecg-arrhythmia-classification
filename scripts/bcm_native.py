"""Reserve unused native patients and cache only the preceding predictions."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from scripts.apv_native import FILE as USED, LATER, first, build, transfer
from src.research import save

FILE = Path("configs/bcm-native.json")


def reserve():
    data = json.loads(LATER.read_text())
    excluded = set(transfer()) | set(json.loads(USED.read_text())["records"])
    excluded.update(k for k, r in first()["yield"].items() if r["sparse"])
    counts = {k: data["counts"][r["segment"]] for k, r in data["records"].items() if k not in excluded}
    roles = {}
    for role, field, size in (("ventricular", "pattern", 24), ("mixed", "S", 8), ("control", "S", 4)):
        keys = [
            k
            for k, r in counts.items()
            if k not in roles and r[field] > 0 and ((r["V"] == 0) == (role == "control"))
        ]
        if len(keys) < size:
            raise ValueError("Insufficient independent native patients")
        for k in sorted(keys, key=lambda k: (-counts[k][field], k))[:size]:
            roles[k] = role
    return dict(roles=roles, records={k: data["records"][k] for k in roles})


if __name__ == "__main__":
    data = reserve()
    save(FILE, data)
    with ProcessPoolExecutor(3) as pool:
        for i, k in enumerate(pool.map(build, data["records"].items()), 1):
            print(i, k, flush=True)
