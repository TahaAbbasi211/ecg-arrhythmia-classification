"""Distinguish stability against clean predictions from reference accuracy."""

import numpy as np
from scipy import signal, ndimage
from src import pipeline, portable
from scripts.evaluate import record, summarize, match_peaks_1to1
from src.research import REPORT, save
from src.datasets import validate, spec


def stability(ref, out):
    pairs = match_peaks_1to1(ref["peaks"], out["peaks"])
    return dict(
        reference=len(ref["peaks"]),
        classified=len(out["peaks"]),
        matched=len(pairs),
        changes=sum(int(ref["pred"][j] != out["pred"][i]) for i, j in pairs),
    )


def perturb(x):
    drop = x.copy()
    drop[len(x) // 2 :] *= 0.2
    t = np.arange(len(x)) / 360
    yield "drop", drop, 360
    yield "rolling_rms", drop / np.sqrt(np.maximum(ndimage.uniform_filter1d(drop**2, 720), 1e-12)), 360
    yield "invert", -x, 360
    yield "drift", x * (1 - 0.8 * t / t[-1]), 360
    yield "clip", np.clip(x, *np.percentile(x, [5, 95])), 360
    yield "wander", x + 0.5 * np.sin(2 * np.pi * 0.25 * t), 360
    yield "mains", x + 0.2 * np.sin(2 * np.pi * 50 * t), 360
    for fs in (128, 180, 200, 250, 256, 360, 500, 1000):
        yield str(fs), signal.resample_poly(x, fs, 360), fs
    for scale in (0.001, 0.01, 0.1, 1, 10, 100, 1000, 1e7):
        yield f"scale_{scale}", x * scale, 360


if __name__ == "__main__":
    bundle = pipeline.load_model()
    freq = np.array([0.1, 0.5, 1, 10, 40, 50, 60, 100])
    sos = pipeline._load_sos()[0]
    h = signal.sosfreqz(sos, worN=freq, fs=360)[1]
    result = dict(gain=dict(zip(map(str, freq), abs(h) ** 2)), max_pole=max(abs(signal.sos2zpk(sos)[1])))
    for key in ["100", "200", "233"]:
        x = np.loadtxt(f"app/samples/record_{key}.csv", delimiter=",", skiprows=1, usecols=-1)
        ref = pipeline.analyze_portable(x, 360, bundle)
        result[key] = {
            name: stability(ref, pipeline.analyze_portable(data, fs, bundle))
            for name, data, fs in perturb(x)
        }
        for seconds in (10, 15, 30):
            cut = x[: seconds * 360]
            subset = {k: ref[k][ref["peaks"] < len(cut)] for k in ("pred", "peaks")}
            result[key][f"clip_{seconds}"] = stability(
                subset, pipeline.analyze_portable(cut, 360, bundle)
            )
        save(REPORT / "dsp.json", result)
        print(key, result[key]["drop"], flush=True)
    validate("nstdb")
    noise = {}
    for db, keys in [("mitdb", ["118", "119"]), ("nstdb", spec("nstdb")["records"][:12])]:
        for key in keys:
            noise[key] = summarize([record(db, key, bundle)], "record")
            save(REPORT / "noise.json", noise)
            print(key, noise[key]["matched"]["macro_f1"], flush=True)
