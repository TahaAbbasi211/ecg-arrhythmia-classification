"""Replicate the frozen group limits without adjusting them on the first 40 patients."""

from pathlib import Path
import json
from scripts.pic_data import prepare, reserve
from scripts.pic_train import split
from scripts.dro_report import read
from src.research import save

FILE = Path("configs/pic-replication.json")


def select():
    old, first = split(read("pic-frozen")["model"])
    return reserve(old | first, (2, 14, 4))


if __name__ == "__main__":
    data = select()
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Changed reservation")
    save(FILE, data)
    prepare(data)
