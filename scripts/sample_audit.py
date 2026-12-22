"""Check notebook 07 offsets and produce reference labels separately from predictions."""

from pathlib import Path
import numpy as np
import wfdb
from src.pipeline import AAMI_MAP, analyze_portable, load_model
from src.datasets import spec
from scripts.evaluate_ds2 import match_peaks_1to1
from src.research import REPORT, save
from src.metrics import matrix, metrics


def audit():
    bundle = load_model()
    references = {}
    scores = {}
    for record, start in [(100, 830), (200, 1090), (233, 110)]:
        path = str(Path(spec("mitdb")["path"]) / str(record))
        r = wfdb.rdrecord(path)
        a = wfdb.rdann(path, "atr")
        x = np.loadtxt(f"app/samples/record_{record}.csv", skiprows=1, usecols=-1, delimiter=",")
        np.testing.assert_allclose(
            x, r.p_signal[start * 360 : (start + 60) * 360, r.sig_name.index("MLII")], rtol=0, atol=5e-5
        )
        ann = [
            (int(i - start * 360), s, AAMI_MAP[s])
            for i, s in zip(a.sample, a.symbol)
            if start * 360 <= i < (start + 60) * 360 and s in AAMI_MAP
        ]
        references[record] = dict(offset_s=start, annotations=ann)
        scores[record] = {}
        for seconds in (10, 15, 30, 60):
            sub = [row for row in ann if row[0] < seconds * 360]
            out = analyze_portable(x[: seconds * 360], 360, bundle)
            pairs = match_peaks_1to1([row[0] for row in sub], out["peaks"])
            pairs = [(i, j) for i, j in pairs if sub[j][2] != "Q"]
            m = matrix(["NSVF".index(sub[j][2]) for _, j in pairs], [out["pred"][i] for i, _ in pairs])
            scores[record][seconds] = dict(
                annotations=len(sub), classified=len(out["peaks"]), matched=metrics(m)
            )
    save(REPORT / "sample_annotations.json", references)
    save(REPORT / "short.json", scores)


if __name__ == "__main__":
    audit()
