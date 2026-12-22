"""Fresh INCART audit. Evaluate the locked DS1 adjustment without model selection."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from threadpoolctl import threadpool_limits
import wfdb

from scripts.s_data import detected
from scripts.s_guard import aggregate
from scripts.s_select import counts
from scripts.s_validate import load_frozen
from src import batch, pipeline
from src.datasets import spec
from src.research import REPORT, save
from src.s_specialist import GUARD, ROBUST_GUARD, second_opinion


def identity(comments):
    matches = [
        m[1]
        for comment in comments
        if (m := re.fullmatch(r"patient\s+(\d+)", comment.strip(), flags=re.I))
    ]
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous patient ID")
    return matches[0]


def check_files(cfg, key, wait):
    for suffix in ("hea", "dat", "atr"):
        name = f"{key}.{suffix}"
        path = Path(cfg["path"]) / name
        deadline = time.monotonic() + wait
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(2)
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["sha256"][name]:
            raise ValueError(f"Bad checksum for {name}")


def evaluate(wait, robust=False):
    cfg = spec("incartdb")
    info, payload = load_frozen()
    ref = pipeline.load_model()
    selected = json.loads((REPORT / "s-nested.json").read_text())
    setting = selected["final_setting"]
    if not selected["passed"] or setting != list(GUARD):
        raise ValueError("Unexpected DS1 decision rule")
    tag = "s-incart"
    if robust:
        winner = json.loads((REPORT / "s-robust.json").read_text())["winner"]
        if not winner or winner["setting"] != list(ROBUST_GUARD):
            raise ValueError("Unexpected robustness setting")
        setting = winner["setting"]
        tag = "s-incart-robust"
    groups = {}
    mapping = {}
    for key in cfg["records"]:
        check_files(cfg, key, wait)
        header = wfdb.rdheader(str(Path(cfg["path"]) / key))
        subject = identity(header.comments)
        mapping[key] = subject
        x, y, missed = detected("incartdb", key)
        scores = batch.predict(ref["model"], x) * ref["decision_weights"]
        base = scores.argmax(1)
        new = second_opinion(payload, info["config"], x, scores, setting)
        np.testing.assert_array_equal(base == 2, new == 2)
        row = groups.setdefault(subject, {})
        for name, pred in (("reference", base), ("candidate", new)):
            for mode, cm in counts(y, pred, missed).items():
                row.setdefault(name, {}).setdefault(mode, np.zeros_like(cm))
                row[name][mode] += cm
        print("Verified", key, flush=True)
    if len(mapping) != 75 or len(groups) != 32:
        raise ValueError("Check INCART header mapping")
    report = aggregate(groups)
    report.update(sha256=info["sha256"], setting=setting, record_to_patient=mapping)
    save(REPORT / f"{tag}.json", report)
    print("Gates passed", report["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait for each missing file")
    parser.add_argument("--robust", action="store_true", help="Secondary DS1 sensitivity setting")
    args = parser.parse_args()
    with threadpool_limits(2):
        evaluate(args.wait, args.robust)
