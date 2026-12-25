"""Refit only on development subjects and check the locally exported specialist scores."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.ns_train import data
from scripts.p_export_controls import binary_model
from scripts.verify_assets import digest, verify
from src.ns_rhythm import WIDTHS, fit_model, predict
from src.research import REPORT, RUN, save


def export():
    verify()
    d = data()
    x = np.load(RUN / "ns-x.npy")
    tr = d["y"] < 2
    manifest = {}
    for name, width in WIDTHS.items():
        model = fit_model(x[tr, :width], d["y"][tr], d["id"][tr])
        path = RUN / f"ns-{name}.json"
        path.write_text(
            json.dumps(binary_model(model), allow_nan=False, separators=(",", ":")), encoding="utf-8"
        )
        check = json.loads(path.read_text())
        actual = np.concatenate([predict(check, x[i : i + 8192]) for i in range(0, len(x), 8192)])
        expected = model.predict_proba(x[:, :width])[:, 1]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        manifest[name] = dict(
            width=width,
            sha256=digest(path),
            bytes=path.stat().st_size,
            rows=len(x),
            max_error=abs(actual - expected).max(),
        )
        print(name, manifest[name], flush=True)
    save(REPORT / "ns-exports.json", manifest)


if __name__ == "__main__":
    with threadpool_limits(2):
        export()
