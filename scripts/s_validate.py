"""Run one frozen specialist against exact production decisions on B and D."""

import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.evaluate import protocols
from scripts.s_data import detected
from scripts.s_freeze import CONFIG, ARTIFACT
from scripts.s_select import counts, qualifies, summary
from scripts.verify_assets import digest, verify
from src import batch, pipeline, s_specialist
from src.datasets import spec, validate
from src.metrics import metrics
from src.research import CFG, REPORT, save


def paired(before, after, draws=2000):
    """Percentile intervals over differences with identical clusters in each draw."""
    n = len(before)
    ids = np.random.default_rng(CFG["seed"]).integers(n, size=(draws, n))

    def scores(cms):
        cm = np.asarray(cms)[ids].sum(axis=1)
        tp = cm.diagonal(axis1=1, axis2=2)[:, :3]
        den = (cm.sum(1) + cm.sum(2))[:, :3]
        return np.divide(2.0 * tp, den, out=np.full(tp.shape, np.nan), where=den > 0)

    delta = scores(after) - scores(before)
    return {
        k: dict(
            interval=np.nanpercentile(d, [2.5, 97.5]) if np.isfinite(d).any() else None,
            valid=int(np.isfinite(d).sum()),
        )
        for k, d in zip("NSV", delta.T)
    }


def load_frozen():
    verify()
    info = json.loads((REPORT / "s-freeze.json").read_text())
    if (
        json.loads(CONFIG.read_text()) != info["config"]
        or digest(CONFIG) != info["config_sha256"]
        or digest(Path("export/ecg_model_v3.json")) != info["config"]["base"]
        or hashlib.sha256(ARTIFACT.read_bytes()).hexdigest() != info["sha256"]
    ):
        raise ValueError("Frozen experiment changed")
    with np.load(ARTIFACT, allow_pickle=False) as artifact:
        return info, dict(artifact)


def audit(db, tag, keys, info, payload, model):
    validate(db)
    original = json.loads((REPORT / f"{tag}.json").read_text())
    rows = {}
    for key in keys:
        x, y, missed = detected(db, key)
        p = batch.predict(model["model"], x)
        base = (p * model["decision_weights"]).argmax(1)
        revised = s_specialist.predict(payload, info["config"], x, base)
        np.testing.assert_array_equal(base == 2, revised == 2)
        ref = counts(y, base, missed)
        for mode, cm in ref.items():
            np.testing.assert_array_equal(cm, original["records"][key][mode]["cm"], err_msg=key)
        rows[key] = dict(reference=ref, candidate=counts(y, revised, missed))
        print(tag, key, flush=True)
    total = {
        kind: {mode: sum(row[kind][mode] for row in rows.values()) for mode in ("matched", "full")}
        for kind in ("reference", "candidate")
    }
    result = dict(
        sha256=info["sha256"],
        unit=original["unit"],
        bootstrap=CFG["bootstrap"],
        records=len(keys),
        passed=qualifies(summary(total["reference"]), summary(total["candidate"])),
    )
    for mode in ("matched", "full"):
        result[mode] = {kind: metrics(cms[mode], original["hours"]) for kind, cms in total.items()}
        result[mode]["delta_f1_95"] = paired(
            *[[r[k][mode] for r in rows.values()] for k in total], draws=CFG["bootstrap"]
        )
    result["by_record"] = {
        key: {kind: {mode: cm.tolist() for mode, cm in modes.items()} for kind, modes in row.items()}
        for key, row in rows.items()
    }
    save(REPORT / f"s-{tag}.json", result)
    print(tag, result["passed"], summary(total["candidate"]), flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        info, payload = load_frozen()
        model = pipeline.load_model()
        audit("mitdb", "B", protocols(), info, payload, model)
        audit("svdb", "D", spec("svdb")["records"], info, payload, model)
