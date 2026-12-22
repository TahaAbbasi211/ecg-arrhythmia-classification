"""Compact an experimental JSON model without touching export/."""

import argparse
import json
from pathlib import Path
from src.pipeline import load_model


def export(path):
    model = load_model(path / "model.json")["model"]
    out = path / "candidate.json"
    out.write_text(json.dumps(model, separators=(",", ":"), allow_nan=False))
    load_model(out)
    print(out, out.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    export(p.parse_args().run)
