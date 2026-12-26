"""Cache label-free features on locked ST Change and unseen Long Term AF records."""

import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import wfdb
from scripts import (
    mlf_evaluate as me,
    vft_review,
    vfc_evaluate,
    vfm_evaluate,
    vfr_evaluate,
    vfa_evaluate,
    dro_evaluate,
    shot_study,
)
from scripts.mlf_data import ROOT
from scripts.tcp_fetch import DATABASES, FILE, EXTRA, CONFIRMATION
from scripts.al_study import rank, rankers
from scripts.dro_data import sha
from src.portable import SignalError
from src.shot_encoder import embed
from src.research import save

CACHE = ROOT / "temporal"
DURATION = {"stdb": 1800, "ltafdb": 3600}


def models():
    return (
        (
            me.vft_evaluate.load(),
            me.vf_policy.load()[1],
            vfc_evaluate.load(),
            vfm_evaluate.load_gate(),
            vfr_evaluate.load(),
            vfa_evaluate.load(),
            me.vfs_evaluate.load(),
            me.frec_evaluate.load(),
        ),
        me.load(),
        dro_evaluate.load(),
        shot_study.load()[1],
        rankers(),
    )


def source(db):
    if db == CONFIRMATION:
        return "ltafdb", json.loads(EXTRA.read_text())["ltafdb"]
    return db, json.loads(FILE.read_text())[db]


def prepare(db, bundle):
    parents, dual, group, nets, rank_models = bundle
    directory = CACHE / db
    directory.mkdir(exist_ok=True, parents=True)
    original, records = source(db)
    index = {}
    for key, hashes in records.items():
        path = ROOT / original / key
        if any(sha(path.with_suffix("." + ext)) != hashes[ext] for ext in ("hea", "dat")):
            raise ValueError("Source changed")
        h = wfdb.rdheader(str(path))
        end = min(h.sig_len, DURATION[original] * h.fs)
        file = directory / f"{key}.npz"
        outcome = "ok"
        try:
            signal = wfdb.rdrecord(str(path), sampto=end).p_signal
            other = signal[:, 1] if h.n_sig > 1 else None
            if other is None:
                outcome = "single lead"
            data = vft_review.compare(
                signal[:, 0], h.fs, *parents, (other, dual), group, export_inputs=True
            )
            if not len(data):
                raise SignalError("no detections")
            peaks, x, p, v = data
        except SignalError as exc:
            outcome = str(exc)
            peaks, p = np.empty(0, int), np.empty(0, int)
            x, v = np.empty((0, 278), np.float32), np.empty(0, bool)
        z = {k: embed(*model, x) for k, model in nets.items()}
        np.savez(file, peaks=peaks, x=x, p=p, valid=v, scores=rank(x, rank_models), **z)
        index[key] = dict(end=end, fs=h.fs, sha256=sha(file), status=outcome)
        print(db, key, outcome, len(peaks), flush=True)
        save(directory / "index.json", index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=(*DATABASES, CONFIRMATION))
    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = models()
        for db in parser.parse_args().sources:
            prepare(db, bundle)
