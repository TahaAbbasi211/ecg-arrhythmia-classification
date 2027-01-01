"""Independently replicate both frozen policies with additional native patients."""

import json
from pathlib import Path
from scripts.cmr_data import reserve, prepare
from scripts.cmr_freeze import split
from src.research import save

FILE = Path("configs/cmr-replication.json")


def select():
    old, first = split()
    return reserve(old | first, (12, 20, 4))


if __name__ == "__main__":
    data = select()
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Changed reservation")
    save(FILE, data)
    prepare(data)
