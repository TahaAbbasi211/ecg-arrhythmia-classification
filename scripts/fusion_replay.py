"""Frozen F scoring on classified beats and paired review of additional S corrections."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.evaluate import protocols
from scripts.fusion_score import combine, compare, changes, flag_metrics
from scripts.ns_inference import specialize
from scripts.p_external import patient_map
from scripts.r_signals import blocks
from scripts.s_data import references
from scripts.s_select import counts
from scripts.train_v3 import fast_filtfilt_sos
from scripts.verify_assets import digest
from scripts.vf_data import HOURS, retained
from scripts.vf_policy import load as parent_load
from scripts.vf_score import evaluate
from src import batch, pipeline, portable
from src.datasets import spec, acquire
from src.fusion import qrs_features
from src.ns_rhythm import predict
from src.research import REPORT, RUN, save
from src.vf_guard import design


def load():
    freeze = json.loads((REPORT / "fusion-frozen.json").read_text())
    if freeze["parent"] != digest(REPORT / "vf-frozen.json"):
        raise ValueError("Changed parent")
    models = {}
    for name, row in freeze["models"].items():
        file = RUN / f"fusion-{name}.json"
        if digest(file) != row["sha256"]:
            raise ValueError("Changed F model")
        models[name] = json.loads(file.read_text())
    return freeze, models, parent_load()


def infer(values, b, bundle):
    freeze, models, (_, tree, parent, previous) = bundle
    pred, keep = retained(values, parent, previous)
    x = qrs_features(b, values["z"])
    q = design(values["f"], values["z"])
    vf = batch.predict(tree, q)[:, :5]
    scores = combine(vf, {k: predict(model, x) for k, model in models.items()})
    return pred, keep, q, vf, scores


def windows(path, db, start, end, v):
    if db == "ltafdb":
        return v["b"]
    r = wfdb.rdrecord(path, sampfrom=int(start), sampto=int(end), physical=db != "ltdb")
    if db == "ltdb":
        signal = r.d_signal[:, 0].astype(float) / 200
    else:
        lead = r.sig_name.index("MLII") if db == "mitdb" else 0
        signal = r.p_signal[:, lead]
    raw = portable.to_360hz(portable.sanitize_signal(signal, r.fs), r.fs)
    xf = fast_filtfilt_sos(pipeline._load_sos()[0], raw)
    b = xf[v["peaks"][v["index"], None] + np.arange(-90, 110)].astype("float32")
    # Verify that cached waveform evidence still corresponds to the raw signal.
    np.testing.assert_allclose(
        np.ptp(b[:, 60:120], axis=1)
        / (np.quantile(np.ptp(b[:, 60:120].astype(float), axis=1), 0.75) + 1e-10),
        v["z"][:, 24],
        rtol=1e-5,
        atol=1e-6,
    )
    return b


def collect(db, bundle):
    cfg = spec(db)
    if db != "ltafdb":
        acquire(db, offline=True)
    records = protocols() if db == "mitdb" else cfg["records"]
    groups = patient_map(records) if db == "edb" else {k: k for k in records}
    cache = (
        RUN / "fusion-af"
        if db == "ltafdb"
        else Path((RUN / ("r-cache.txt" if db == "ltdb" else "r-replay.txt")).read_text())
    )
    path = RUN / f"vf-{db}.npz"
    checks = json.loads((RUN / f"vf-{db}.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != checks["sha256"]:
        raise ValueError("Changed S cache")
    with np.load(path) as old:
        cached = dict(old)
    keys = cached["keys"]
    raw = np.zeros_like(cached["before"])
    confirmed = np.zeros_like(raw)
    offset = 0
    rows = []
    for j, key in enumerate(records):
        path = str(Path(cfg["path"]) / key)
        header = wfdb.rdheader(path)
        ann = wfdb.rdann(path, "atr")
        idx = [i for i, s in enumerate(ann.symbol) if s in pipeline.AAMI_MAP]
        times = ann.sample[idx]
        labels = np.array(["NSVFQ".index(pipeline.AAMI_MAP[ann.symbol[i]]) for i in idx], int)
        intervals = [(0, header.sig_len)]
        if db == "ltdb":
            intervals = blocks(header.sig_len, header.fs)
        if db == "ltafdb":
            w = 3600 * header.fs
            intervals = [(i * w, (i + 1) * w) for i in range(HOURS)]
        group = list(keys).index(groups[key])
        for i, (start, end) in enumerate(intervals):
            name = f"{key}-{i}.npz" if db in ("ltdb", "ltafdb") else f"{db}-{key}.npz"
            with np.load(cache / name) as data:
                v = dict(data)
            if int(v["start"]) != start or int(v["end"]) != end:
                raise ValueError("Block mismatch")
            pred, keep, q, vf, scores = infer(v, windows(path, db, start, end, v), bundle)
            centers = v["peaks"][v["index"]]
            use = (times >= start) & ((times < end) | ((times == end) & (end == header.sig_len)))
            a = np.rint((times[use] - start) * 360.0 / header.fs).astype(int)
            y, missed = references(centers, a, labels[use])
            raw[group] += counts(y, pred, missed)["full"]
            kept_y, miss = references(centers[keep], a, labels[use])
            confirmed[group] += counts(kept_y, pred[keep], miss)["full"]
            sel = keep & (pred == 1)
            ids = slice(offset, offset + int(sel.sum()))
            np.testing.assert_array_equal(q[sel], cached["x"][ids])
            np.testing.assert_array_equal(kept_y[pred[keep] == 1], cached["y"][ids])
            if not (cached["unit"][ids] == groups[key]).all():
                raise ValueError("Patient mismatch")
            offset = ids.stop
            rows.append(
                dict(
                    y=y,
                    vf=vf,
                    sel=sel,
                    unit=np.full(len(y), group),
                    **{k: s for k, s in scores.items() if k != "vf"},
                )
            )
        if j % 5 == 0 or db in ("ltdb", "ltafdb"):
            print(db, j + 1, key, flush=True)
    if offset != len(cached["y"]):
        raise ValueError("Incomplete S replay")
    np.testing.assert_array_equal(confirmed, cached["before"])
    old = json.loads((REPORT / f"vf-{db}.json").read_text())
    np.testing.assert_array_equal(raw.sum(0), old["production"]["cm"])
    return {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}, raw, cached


def score(db, bundle):
    freeze, _, (_, _, parent, models) = bundle
    rows, raw, cached = collect(db, bundle)
    y, vf, sel, unit = [rows.pop(k) for k in ("y", "vf", "sel", "unit")]
    rows["vf"] = vf[:, 3]
    primary = freeze["primary"]
    keys = cached["keys"]
    pooled = compare(y, rows, vf, freeze["thresholds"], raw[:, 3, 4].sum())
    groups = {}
    old = vf.argmax(1) == 3
    flag = rows[primary] >= freeze["thresholds"][primary]
    for i, k in enumerate(keys):
        m = unit == i
        groups[k] = {
            name: flag_metrics(y[m], mask[m], raw[i, 3, 4])
            for name, mask in (("previous", old), ("primary", flag))
        }
    proposal = specialize(cached["x"][:, :133], parent, models)["consensus"] == 0
    masks = changes(proposal, vf[sel], rows[primary][sel], freeze["limit"])
    result = evaluate(keys, cached["before"], cached["unit"], cached["y"], vf[sel], masks)
    previous = json.loads((REPORT / f"vf-{db}.json").read_text())["policies"]["cautious"]
    np.testing.assert_array_equal(previous["cm"], result["policies"]["previous"]["cm"])
    before = cached["before"].copy()
    for i, k in enumerate(keys):
        change = np.array(previous["by_unit"].get(k, [0] * 6))
        np.testing.assert_array_equal(change, result["policies"]["previous"]["by_unit"].get(k, [0] * 6))
        before[i, :, 1] -= change[[0, 1, 2, 3, 5]]
        before[i, :, 0] += change[[0, 1, 2, 3, 5]]
    remaining = ~masks["previous"]
    extra = evaluate(
        keys,
        before,
        cached["unit"][remaining],
        cached["y"][remaining],
        vf[sel][remaining],
        {k: v[remaining] for k, v in masks.items() if k != "previous"},
    )
    for k in extra["policies"]:
        np.testing.assert_array_equal(extra["policies"][k]["cm"], result["policies"][k]["cm"])
    save(
        REPORT / f"fusion-{db}.json",
        dict(
            primary=primary,
            pooled=pooled,
            groups=groups,
            S_vs_guard=extra,
            S_vs_confirmation=result["policies"]["screened"],
        ),
    )
    print(db, pooled[primary], flush=True)


if __name__ == "__main__":
    bundle = load()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", choices=bundle[0]["retrospective"])
    with threadpool_limits(1):
        score(parser.parse_args().db, bundle)
