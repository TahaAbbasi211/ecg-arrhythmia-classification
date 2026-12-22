"""Deterministic transformations of bundled samples. Predictions are regression targets."""

import json
from pathlib import Path
import numpy as np
from src.pipeline import analyze_portable, load_model
from src.explain import explain
from src.features_v3 import FEATURE_NAMES


def cases():
    model = load_model()
    x = np.loadtxt("app/samples/record_100.csv", skiprows=1, usecols=-1, delimiter=",")
    for key in ["full", "drop", "short", "noise", "180hz", "flat"]:
        v = x.copy()
        rate = 360
        if key == "drop":
            v[len(v) // 2 :] *= 0.2
        if key == "short":
            v = v[:3600]
        if key == "noise":
            v += ((np.arange(len(v)) * 17 % 37) - 18) * 0.012
        if key == "180hz":
            v = v[::2]
            rate = 180
        if key == "flat":
            v[:] = 0
        out = analyze_portable(v, rate, model)
        pred = out["pred"]
        checks = []
        if len(pred):
            margin = np.diff(np.sort(out["scores"], axis=1)[:, -2:], axis=1)
            for i in sorted({int(margin.argmin()), *np.flatnonzero(pred == 1).tolist()}):
                row = out["features"][i]
                _, delta = explain(model["model"], row, int(pred[i]))
                checks.append(
                    dict(
                        index=i,
                        features=row.tolist(),
                        effects={FEATURE_NAMES[j]: delta[j] for j in np.argsort(-abs(delta))[:5]},
                    )
                )
        yield (
            key,
            dict(
                rate=rate,
                quality=out["quality"],
                peaks=out["peaks"].tolist(),
                pred=pred.tolist(),
                raw=out["proba"].tolist(),
                scores=out["scores"].tolist(),
                checks=checks,
            ),
        )


if __name__ == "__main__":
    Path("export/regression.json").write_text(json.dumps(dict(cases()), separators=(",", ":")))
