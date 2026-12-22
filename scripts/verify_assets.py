"""Check authoritative deployment artifacts, optionally copy to mobile."""

import argparse
import hashlib
import json
from pathlib import Path
from src.pipeline import load_model, CLASSES, ROOT


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify(sync=False):
    root = Path(ROOT)
    src = root / "export"
    model = src / "ecg_model_v3.json"
    cfg = src / "ecg_config.json"
    payload = load_model(model)["model"]
    c = json.loads(cfg.read_text())
    for k, v in dict(
        schema_version=3,
        feature_count=84,
        fs=360,
        pre=90,
        post=110,
        classes=CLASSES,
        model_file=model.name,
        decision_weights=payload["decision_weights"],
    ).items():
        if c.get(k) != v:
            raise ValueError(f"Invalid config {k}")
    registry = json.loads((src / "registry.json").read_text())
    if registry != dict(
        id="hgb-3.1",
        family="HGB",
        version="3.1",
        engine="3.2",
        schema=3,
        classes=CLASSES[:3],
        input="single lead, resampled to 360 Hz",
        output="uncalibrated weighted score",
        calibration=None,
        training="mitdb 1.0.0 DS1",
        report="docs/research/patient_independent_results.md",
        status="offline research",
        sha256=digest(model),
        bytes=model.stat().st_size,
        config_sha256=digest(cfg),
    ):
        raise ValueError("Frozen registry mismatch")
    for path in [model, cfg]:
        dest = root / "mobile/assets" / path.name
        if sync:
            dest.write_bytes(path.read_bytes())
        if digest(dest) != digest(path):
            raise ValueError(f"Out of sync: {dest}")
    print("Verified", registry["id"], registry["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sync", action="store_true")
    verify(parser.parse_args().sync)
