"""Reserve screened native patients separate from development and prototype donors."""

import json
from pathlib import Path
from scripts.cmr_data import reserve, prepare
from scripts.cmr_extension import groups
from src.research import save

FILE = Path("configs/pic.json")


def development():
    past, last = groups()
    return past | last


def select():
    return reserve(development(), (18, 16, 6))


if __name__ == "__main__":
    data = select()
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Changed reservation")
    save(FILE, data)
    prepare(data)
