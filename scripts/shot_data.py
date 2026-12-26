"""Reproduce the previous confirmed classifier and separate patient calibration from evaluation."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import wfdb
from scripts import dro_evaluate as de
from scripts.dro_data import CACHE, sha
from scripts.dro_freeze import development_scores, RULE
from scripts.dro_train import blocks, core
from scripts.frec_metrics import update
from scripts.mlf_external import SIZE, ROOT, decode
from scripts.mlf_freeze import events
from scripts.mlf_prepare import raw, leads
from scripts.s_data import detector_inputs, match_peaks_1to1
from scripts.verify_assets import digest
from src import pipeline
from src.datasets import spec
from src.dro_policy import decisions, supported
from src.research import CFG, REPORT, RUN, save

SOURCES = ("mitdb", "edb", "ltstdb", "svdb", "ltdb")
OUT = CACHE / "shots"


def prior_report(db):
    result = {}
    if db in ("svdb", "ltdb"):
        docs = {"full": json.loads((REPORT / f"frec-combo-{db}.json").read_text())}
        name = "combined"
    elif db == "development":
        docs = {"full": json.loads((REPORT / "dro-followup-development.json").read_text())}
        name = "confirmed"
    else:
        docs = json.loads((REPORT / f"dro-support-{db}.json").read_text())
        name = "confirmed"
    for arm, d in docs.items():
        cm = update(np.array(d["reference_cm"]), np.array(d["models"][name]["by_unit"]))
        result.update({(arm, u): m for u, m in zip(d["keys"], cm, strict=True)})
    return result


def boundary(row, b, start_index):
    """Count unmatched references after the split using the identical one-to-one assignment."""
    db, key, start = row["db"], row["key"], row["start"]
    if db == "ltstdb":
        path = str(ROOT / db / key)
        h = wfdb.rdheader(path)
        signal = decode((ROOT / db / f"{key}-{start}.bin").read_bytes(), h)[:, 0]
        centers = detector_inputs(raw(signal, h.fs))[1]
        end = start + SIZE
    else:
        path = str(Path(spec(db)["path"]) / key)
        h = wfdb.rdheader(path)
        end = h.sig_len + 1
        if row.get("development"):
            signal, fs = leads(db, key)
            centers = detector_inputs(raw(signal[:, 0], fs))[1]
        else:
            cache = Path((RUN / ("r-cache.txt" if db == "ltdb" else "r-replay.txt")).read_text())
            file = f"{db}-{key}.npz" if db in ("mitdb", "edb") else row["file"]
            with np.load(cache / file) as r:
                centers = r["peaks"][r["index"]]
                if db == "ltdb":
                    end = int(r["end"]) + (int(r["end"]) == h.sig_len)
    ann = wfdb.rdann(path, "atr")
    # The development parent retains every annotated beat, including pre-zero INCART events.
    window = (
        np.arange(len(ann.sample))
        if row.get("development")
        else np.flatnonzero((ann.sample >= start) & (ann.sample < end))
    )
    idx = [j for j in window if ann.symbol[j] in pipeline.AAMI_MAP]
    a = np.rint((ann.sample[idx] - start) * 360.0 / h.fs).astype(int)
    labels = np.array(["NSVFQ".index(pipeline.AAMI_MAP[ann.symbol[i]]) for i in idx], int)
    used = np.zeros(len(a), bool)
    y = np.full(len(centers), 5, int)
    for i, j in match_peaks_1to1(a, centers, CFG["tolerance"]):
        y[i] = labels[j]
        used[j] = True
    np.testing.assert_array_equal(y, b["y"])
    np.testing.assert_array_equal(np.bincount(labels[~used], minlength=5)[:4], b["missed"])
    cut = (centers[start_index - 1] + centers[start_index]) / 2
    return np.bincount(labels[(~used) & (a >= cut)], minlength=5)[:4]


def development():
    d, x, data = core()
    scores, _ = development_scores(d)
    for i, key in enumerate(d["records"]):
        j = d["rec"] == i
        db = d["subjects"][i].split("-")[0]
        p = data["prior"][j]
        valid = data["valid"][j]
        masks, score = decisions(
            p, valid, data["low"][j], x[j, 55], {k: v[j] for k, v in scores.items()}, RULE, 360
        )
        prior = np.where(supported(p, x[j], score, masks)["confirmed"], 3, p)
        yield (
            dict(key=str(key), start=0, patient=d["subjects"][i], arm="full", db=db, development=True),
            dict(
                x=x[j],
                valid=valid,
                y=d["y"][j],
                prior=prior,
                missed=d["missed"][i],
                index=np.flatnonzero(j),
            ),
        )


def external(db):
    bundle = de.load()
    if db in de.EXTERNAL and digest(CACHE / db / "index.json") != bundle[0]["cohorts"][db]:
        raise ValueError("Cache does not match previous replay")
    for row, b in blocks(db):
        name = Path(row["file"]).stem
        start = row.get("start", 0)
        if db == "ltstdb":
            key, offset = name.split("-")
            start = int(offset)
        else:
            key = row["patient"] if db == "ltdb" else name.split("-")[-1]
        p = b["prior"]
        if db in de.EXTERNAL:
            masks, score, _ = de.infer(
                b["x"], p, b["valid"], b["low"], 360 if db == "mitdb" else 250, bundle
            )
            p = np.where(supported(p, b["x"], score, masks)["confirmed"], 3, p)
        yield (
            dict(row, key=key, db=db, start=start),
            dict(x=b["x"], valid=b["valid"], y=b["y"], prior=p, missed=b["cm"][:4, 5]),
        )


def prepare(db):
    folder = OUT / db
    folder.mkdir(exist_ok=True, parents=True)
    ref = prior_report(db)
    groups = defaultdict(list)
    for row, b in development() if db == "development" else external(db):
        groups[row["arm"], row["patient"]].append((row, b))
    if set(groups) != set(ref):
        raise ValueError("Population changed")
    index = []
    for (arm, patient), items in sorted(groups.items()):
        items.sort(key=lambda t: (t[0]["key"], t[0]["start"]))
        joined = {k: np.concatenate([b[k] for _, b in items]) for k in items[0][1] if k != "missed"}
        n = len(joined["y"])
        stop = n // 5
        begin = min(n, stop + 3)
        missed = np.zeros(4, int)
        all_missed = np.zeros(4, int)
        offset = 0
        for row, b in items:
            all_missed += b["missed"]
            if offset >= begin:
                missed += b["missed"]
            elif offset + len(b["y"]) > begin and b["missed"].any():
                missed += boundary(row, b, begin - offset)
            offset += len(b["y"])
        y, p = joined["y"], joined["prior"]
        original = events(y, p, all_missed)
        np.testing.assert_array_equal(ref[arm, patient], original)
        before = events(y[begin:], p[begin:], missed)
        removed = events(y[:begin], p[:begin], all_missed - missed)
        np.testing.assert_array_equal(before + removed, original)
        path = folder / f"{arm}-{patient}.npz"
        np.savez(path, **joined, cm=before, removed=removed)
        index.append(
            dict(patient=patient, arm=arm, file=path.name, n=n, stop=stop, begin=begin, sha256=sha(path))
        )
        if len(index) % 10 == 0:
            print(db, len(index), flush=True)
    save(folder / "index.json", index)
    print(db, "verified", len(index), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=("development", *SOURCES))
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for db in parser.parse_args().sources:
            prepare(db)
