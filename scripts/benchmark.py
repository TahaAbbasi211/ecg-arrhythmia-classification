"""Desktop benchmark. Timings in milliseconds, memory in bytes."""

import time
import sys
import numpy as np
from src import pipeline, portable, batch
from src.research import CFG, REPORT, save


def peak():
    if sys.platform == "win32":
        import ctypes as ct

        counters = (ct.c_size_t * 11)()
        ct.windll.kernel32.GetCurrentProcess.restype = ct.c_void_p
        handle = ct.c_void_p(ct.windll.kernel32.GetCurrentProcess())
        if not ct.windll.psapi.GetProcessMemoryInfo(handle, ct.byref(counters), ct.sizeof(counters)):
            raise OSError("Working set unavailable")
        return counters[1]
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def bench(seconds):
    times = {}

    def timed(key, fn, *args):
        t = time.perf_counter()
        out = fn(*args)
        times[key] = (time.perf_counter() - t) * 1000
        return out

    def read():
        return np.loadtxt("app/samples/record_100.csv", skiprows=1, usecols=-1, delimiter=",")

    x = np.resize(timed("import60", read), 360 * seconds)
    b = timed("load", pipeline.load_model)
    sos, det = pipeline._load_sos()
    xf = timed("filter", portable.filtfilt, sos, x)
    peaks = timed("detect", portable.detect_rpeaks, xf, det)
    out = timed("segment_features_predict", pipeline._classify, xf, peaks, b)
    f = out["features"]

    def scalar():
        return np.array([portable.hgb_predict_proba(b["model"], row) for row in f])

    p = timed("scalar", scalar)
    q = timed("batch", batch.predict, b["model"], f)
    times["delta"] = float(abs(p - q).max())
    times["changed"] = int(
        ((p * b["decision_weights"]).argmax(1) != (q * b["decision_weights"]).argmax(1)).sum()
    )
    timed("portable", pipeline.analyze_portable, x, 360, b)
    times["process_peak_bytes"] = peak()
    return times


if __name__ == "__main__":
    bench(10)
    data = {}
    for seconds in CFG["benchmark"]:
        data[seconds] = [bench(seconds) for _ in range(3)]
        print(seconds, data[seconds][-1], flush=True)
        save(REPORT / "benchmark.json", data)
