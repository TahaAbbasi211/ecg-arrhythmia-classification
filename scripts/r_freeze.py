"""Freeze the post-detector confirmation rules before reading test annotations."""

import json
from itertools import product
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from scripts.p_export_controls import binary_model
from scripts.p_train import development
from scripts.r_train import WIDTHS, fit
from scripts.s_select import counts, summary
from scripts.verify_assets import digest, verify
from src import batch
from src.p_decision import decide, protected_score
from src.r_verify import confirm
from src.research import REPORT, RUN, save


def search(labels, y, shape, timing, z):
    # Seek improvement without removing any matched event across the three label paths.
    subset = np.flatnonzero(shape >= 0.5)
    y, shape, timing, z = [v[subset] for v in (y, shape, timing, z)]
    positive = np.stack([a[subset] == 1 for a in labels.values()])
    options = {}
    for mode in ("S", "all"):
        candidates = []
        for a, b, c in product(
            (0.50, 0.75, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999),
            (0, 0.5, 0.75, 0.9, 0.95, 0.98),
            (0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 1.0),
        ):
            matched = (shape >= a) & (timing >= b) & (z[:, 27] <= c)
            remove = matched & positive.any(axis=0) if mode == "S" else matched
            if (y[remove] != 5).any() or not remove.any():
                continue
            gain = (positive & remove).sum(1)
            key = (
                (int(gain.min()), int(gain.sum()))
                if mode == "S"
                else (int(remove.sum()), int(gain.min()))
            )
            candidates.append((key, (a, b, -c)))
        if not candidates:
            raise ValueError("No operating point without misses")
        key, (a, b, c) = max(candidates)
        options[mode] = dict(shape=a, timing=b, slope=-c, eligible=len(candidates))
    return options


def assess(d, labels, shape, timing, z, rules):
    result = {}
    for source, records in [
        ("ds1", np.char.startswith(d["subjects"], "mitdb-")),
        ("incart", np.char.startswith(d["subjects"], "incartdb-")),
        ("pooled", np.ones(len(d["subjects"]), bool)),
    ]:
        idx = records[d["rec"]]
        y = d["y"][idx]
        missed = d["missed"][records].sum(0)
        rows = {}
        for name, p in labels.items():
            for mode in ("none", "S", "all"):
                remove = confirm(p, shape, timing, z, rules, mode)[idx]
                if (y[remove] != 5).any():
                    raise ValueError("Unexpected matched event rejection")
                cms = counts(y[~remove], p[idx][~remove], missed)
                rows[f"{name}-{mode}"] = dict(
                    metrics=summary(cms), cm=cms, removed=int(remove.sum()), matched_removed=0
                )
        result[source] = rows
    return result


def freeze():
    verify()
    d = development()
    z = np.load(RUN / "r-input.npy")
    scores = {name: np.load(RUN / f"r-{name}.npy") for name in WIDTHS}
    checks = {}
    y = d["y"]
    for name, p in scores.items():
        if p.shape != y.shape or not np.isfinite(p).all():
            raise ValueError("Incomplete scores")
        checks[name] = dict(
            ap=average_precision_score(y == 5, p),
            at_95=np.bincount(y[p >= 0.95], minlength=6),
            at_99=np.bincount(y[p >= 0.99], minlength=6),
        )
    with np.load(RUN / "p-context.npz") as ctx:
        f = ctx["f"]
    labels = {"base": d["scores"].argmax(1)}
    controls = json.loads((REPORT / "p-control-exports.json").read_text())
    for name, info in controls.items():
        path = RUN / f"p-{name}.json"
        if digest(path) != info["sha256"]:
            raise ValueError("Control mismatch")
        rule = json.loads(path.read_text())
        p = np.load(RUN / f"p-{name}.npy")[0]
        labels[name] = decide(
            d["scores"], protected_score(d["scores"], p, f, rule["qrs_floor"]), rule["setting"]
        )
    shape, timing = scores["shape"], scores["timing"]
    rules = search(labels, y, shape, timing, z)
    results = assess(d, labels, shape, timing, z, rules)
    save(REPORT / "r-development.json", dict(rules=rules, verifiers=checks, results=results))
    print(rules, checks, flush=True)
    for k, row in results["pooled"].items():
        print(k, row["removed"], row["metrics"]["full"]["S_precision"], flush=True)
    archives = {}
    for name in ("shape", "timing"):
        x = z[:, : WIDTHS[name]]
        m = fit(x, y)
        path = RUN / f"r-{name}.json"
        path.write_text(
            json.dumps(binary_model(m), allow_nan=False, separators=(",", ":")), encoding="utf-8"
        )
        restored = json.loads(path.read_text())
        expected = m.predict_proba(x)[:, 1]
        actual = np.concatenate(
            [batch.predict(restored, x[i : i + 8192])[:, 1] for i in range(0, len(x), 8192)]
        )
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        archives[name] = dict(
            sha256=digest(path),
            bytes=path.stat().st_size,
            max_error=float(abs(expected - actual).max()),
            rows=len(x),
        )
    save(
        REPORT / "r-frozen.json",
        dict(
            models=archives,
            controls=controls,
            rules=rules,
            baseline=digest(Path("export/ecg_model_v3.json")),
            primary="base-S",
            secondary=["base-all", "p_tree-S", "p_tree-all", "rr_tree-S", "rr_tree-all"],
            fresh="ltdb",
            retrospective=["mitdb strict DS2", "svdb", "edb"],
        ),
    )
    print("Frozen", archives)


if __name__ == "__main__":
    with threadpool_limits(2):
        freeze()
