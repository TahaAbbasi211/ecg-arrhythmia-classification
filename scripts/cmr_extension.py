"""Freeze the supplementary arm after the first native comparison."""

import json
from pathlib import Path
import numpy as np
from scripts.cmr_cache import cached
from scripts.cmr_reserve import FILE, select
from scripts.cmr_freeze import fit, split
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.cmr import policy
from src.cmr_extension import additional, EXTRA
from src.research import REPORT, save


def sources():
    files = [
        FILE,
        Path("scripts/cmr_reserve.py"),
        Path("scripts/cmr_extension.py"),
        Path("src/cmr_extension.py"),
        REPORT / "cmr-results.json",
        REPORT / "cmr-frozen.json",
    ]
    return {f.as_posix(): digest(f) for f in files}


def groups():
    first, second = split()
    data = json.loads(FILE.read_text())
    if data != select():
        raise ValueError("Changed reservation")
    records = data["records"]
    past = first | second
    hashes = {a["hashes"]["dat"] for a in [*past.values(), *records.values()]}
    if len(hashes) != len(past) + len(records) or past.keys() & records.keys():
        raise ValueError("Patient or waveform overlap")
    return past, records


if __name__ == "__main__":
    past, _ = groups()
    rows = [cached(k) for k in past]
    d = {n: np.concatenate([r[n] for r in rows]) for n in ("x", "ok", "ref36", "ref54", "patient")}
    p = np.arange(len(d["x"]))
    _, prior = policy((p, np.ones(len(p), int)), p, d["x"], d["ok"], read("cmr-frozen"))
    valid, z = additional(d["x"], d["ok"])
    select_rows = valid & ~prior["active"]
    y = (d["ref36"] == 2) & (d["ref54"] == 2)
    cfg = fit(z[select_rows], y[select_rows], d["patient"][select_rows])
    cfg["routes"] = EXTRA
    save(REPORT / "cmr-extension.json", dict(cfg, sources=sources()))
