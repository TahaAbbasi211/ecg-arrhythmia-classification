"""Load the research model together with its disjoint prototype bank."""

from functools import lru_cache
from scripts.arr_cache import split
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.research import REPORT


@lru_cache(None)
def settings():
    model = read("pim-frozen")
    previous = read("mvr-frozen")
    bank = read("pim-bank")
    if split() != model["roles"] or previous["roles"] != split():
        raise ValueError("Training participants changed")
    if bank["encoder"] != digest(REPORT / "pim-frozen.json"):
        raise ValueError("Prototype encoder changed")
    for c in "NSV":
        if not set(bank["bank"][c]) <= set(model["roles"]["train"]):
            raise ValueError("Non-training patient in prototype bank")
    return dict(model=model, previous=previous, bank=bank["bank"])
