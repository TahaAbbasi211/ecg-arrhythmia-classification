import numpy as np
from time import perf_counter
from src import pipeline
from src.streaming import Buffered, replay
from src.research import REPORT, save
from scripts.evaluate_ds2 import match_peaks_1to1
from scripts.benchmark import peak

if __name__ == "__main__":
    bundle = pipeline.load_model()
    x = np.loadtxt("app/samples/record_100.csv", skiprows=1, usecols=-1, delimiter=",")
    ref = pipeline.analyze_portable(x, 360, bundle)
    results = {}
    for name, args in [
        ("clean", {}),
        ("jitter", dict(jitter=0.04, size=45, speed=2)),
        ("loss", dict(loss=0.01, noise=0.01)),
    ]:
        reader = Buffered(360, bundle)
        events = []
        candidates = []
        delays = []
        for packet in replay(x, 360, **args):
            start = perf_counter()
            c, e = reader.push(packet)
            delays.append(perf_counter() - start)
            candidates.extend(c)
            events.extend(e)
        pairs = match_peaks_1to1(ref["peaks"], [round(t * 360) for t, _, _ in events])
        det = match_peaks_1to1(ref["detected_peaks"], np.rint(np.array(candidates) * 360))
        results[name] = dict(
            args=args,
            packets=len(delays),
            gaps=reader.gaps,
            events=len(events),
            offline=len(ref["peaks"]),
            matched=len(pairs),
            changed=sum(int(events[i][1] != ref["pred"][j]) for i, j in pairs),
            processing_ms=np.percentile(delays, [50, 95, 100]) * 1000,
            throughput=len(x) / sum(delays),
            process_peak_bytes=peak(),
            candidate_count=len(candidates),
            candidate_matches=len(det),
            candidate_offset_ms=np.percentile(
                [candidates[i] - ref["detected_peaks"][j] / 360 for i, j in det], [5, 50, 95]
            )
            * 1000
            if det
            else None,
            delay_s=np.percentile([end - t for t, _, end in events], [5, 50, 95]) if events else None,
        )
    save(REPORT / "stream.json", results)
