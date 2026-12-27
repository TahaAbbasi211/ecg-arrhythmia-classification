"""Rebuild full ECG timelines, preserving the previous sparse metric comparator."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.dro_report import read
from scripts.r_signals import blocks
from scripts.s_data import detector_inputs, references
from scripts.mlf_prepare import raw
from scripts.mlf_freeze import events
from scripts.cp_report import frozen
from scripts.vft_metrics import summary
from src.pipeline import AAMI_MAP
from src.conformal_review import select
from src.domain_review import changes
from src.replay_metric import decide
from src.datasets import spec, acquire
from src.research import RUN
from src.vfs_policy import route


def restore(p, y, cp, ha, mr, policies):
    cp_rule, domain, metric = policies
    if not np.array_equal(np.flatnonzero(p == 3), [i for i, _, _ in cp["calls"]]):
        raise ValueError("Changed original F")
    out = p.copy()
    for i, (_, action) in select({i: s for i, s, _ in cp["calls"]}, cp_rule).items():
        if action == "REVIEW":
            out[i] = 6
    items = []
    for i, orig, src, label, *rest in ha["items"]:
        if p[i] != orig or out[i] != src or y[i] != label:
            raise ValueError("Changed ensemble timeline")
        items.append([i, orig, src, *rest])
    for i, c in changes(items, domain, "guarded").items():
        out[i] = c
    rows = mr["rows"]
    if rows:
        ids, prior, labels = [np.array([r[i] for r in rows]) for i in range(3)]
        np.testing.assert_array_equal(out[ids], prior)
        np.testing.assert_array_equal(y[ids], labels)
        for i, c in decide(ids, prior, np.array([r[3:] for r in rows]), metric, "sparse").items():
            out[i] = c
    return out


def high_rate(signal, fs, centers, b, x, p, models):
    from scripts import (
        vfs_evaluate as ssl,
        frec_evaluate as rec,
        mlf_evaluate as ml,
        dro_evaluate as dro,
    )
    from scripts.mlf_prepare import secondary
    from scripts.dro_data import encode
    from src.r_verify import evidence
    from src.fusion import qrs_features
    from src import vfs_policy, frec_policy as fp
    from src.multilead import inputs, reliable
    from src.dro_policy import supported

    if not models:
        models.extend(m.load() for m in (ssl, rec, ml, dro))
    q = qrs_features(b, evidence(x, b))
    flags = ssl.infer(b, q, p, fs, models[0])[1]
    p = vfs_policy.revise(p, flags["review"])
    masks, _ = rec.infer(b, q, p, fs, models[1])
    p = fp.revise(p, fp.combine(p, masks)["combined"])
    other = secondary(signal, fs, centers)
    masks, low, _ = ml.infer(b, other, q, p, fs, models[2])
    p = fp.revise(p, masks["fusion"])
    features = encode(*inputs(b, other, q))
    masks, s, _ = dro.infer(features, p, reliable(b, other), low, fs, models[3])
    return fp.revise(p, supported(p, features, s, masks)["confirmed"])


def prepare(db):
    acquire(db, offline=True)
    cp, ha, mr = [read(k + "-" + db)["groups"]["full"] for k in ("cp", "ha", "mr")]
    policies = frozen()["primary"], read("ha-frozen"), read("mr-frozen")
    cache = RUN / "vfa-cache" / db
    checks = {
        row["file"]: row["decisions"] for row in json.loads((cache / "index.json").read_text())["blocks"]
    }
    out = RUN / "mt" / db
    out.mkdir(parents=True, exist_ok=True)
    models = []
    total = np.zeros((6, 7), int)
    for key in cp:
        path = str(Path(spec(db)["path"]) / key)
        header = wfdb.rdheader(path)
        ann = wfdb.rdann(path, "atr")
        idx = [i for i, s in enumerate(ann.symbol) if s in AAMI_MAP]
        times = ann.sample[idx]
        labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in idx], int)
        spans = blocks(header.sig_len, header.fs) if db == "ltdb" else [(0, header.sig_len)]
        records = []
        missed = np.zeros(4, int)
        for j, (start, end) in enumerate(spans):
            name = f"{key}-{j}.npz" if db == "ltdb" else f"{db}-{key}.npz"
            file = cache / name
            if hashlib.sha256(file.read_bytes()).hexdigest() != checks[name]:
                raise ValueError("Changed routing")
            r = wfdb.rdrecord(path, sampfrom=int(start), sampto=int(end), physical=db != "ltdb")
            lead = header.sig_name.index("MLII") if db == "mitdb" else 0
            signal = r.d_signal[:, 0].astype(float) / 200 if db == "ltdb" else r.p_signal[:, lead]
            x, centers, b = detector_inputs(raw(signal, r.fs))
            b, x = b.astype("f"), x.astype("f")
            with np.load(file) as old:
                p = route(old["previous"], old["hybrid"], r.fs)
            if r.fs >= 180:
                p = high_rate(r.p_signal[:, 1 - lead], r.fs, centers, b, x, p, models)
            use = (times >= start) & ((times < end) | ((times == end) & (end == header.sig_len)))
            y, m = references(
                centers, np.rint((times[use] - start) * 360.0 / r.fs).astype(int), labels[use]
            )
            missed += m
            records.append(dict(b=b, x=x, p=p, y=y, segment=np.full(len(y), j)))
        data = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
        y, p = data["y"], data["p"]
        np.testing.assert_array_equal(events(y, p, missed), cp[key]["cm"], err_msg=key)
        base = restore(p, y, cp[key], ha[key], mr[key], policies)
        cm = events(y, base, missed)
        total += cm
        np.savez(out / (key + ".npz"), **data, base=base, cm=cm)
        print(db, key, len(y), cm[3].tolist(), flush=True)
    if summary(total) != read("mr-summary")[db]["full"]["methods"]["sparse"]["after"]:
        raise ValueError("Different metric comparator")
    print("verified", db, total[3], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=("svdb", "mitdb", "ltdb"))
    with threadpool_limits(1):
        for db in parser.parse_args().sources:
            prepare(db)
