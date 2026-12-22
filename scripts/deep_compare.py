"""Matched detector versus reference centers on the same DS1 validation patients."""

import torch
import numpy as np
import wfdb
from src.metrics import metrics, matrix
from src.deep_learning import BeatNet, sequences
from src.research import CFG, RUN, REPORT, save
from src.grouped import folds
from src.pipeline import _load_sos
from src.datasets import spec
from src import portable
from scripts.train_v3 import fast_filtfilt_sos
from scripts.evaluate_ds2 import match_peaks_1to1


def detected(g, pos):
    r = wfdb.rdrecord(f"{spec('mitdb')['path']}/{g}")
    main, det = _load_sos()
    xf = fast_filtfilt_sos(main, r.p_signal[:, r.sig_name.index("MLII")])
    peaks = portable.detect_rpeaks(xf, det, filter_fn=fast_filtfilt_sos)
    used = peaks[1:-1]
    beats = np.array([xf[p - 90 : p + 110] for p in used])
    intervals = np.column_stack([np.diff(peaks)[:-1], np.diff(peaks)[1:]])
    i, j = np.array(match_peaks_1to1(pos, used)).T
    return beats, intervals, i, j


def predict(net, b, rr):
    x = torch.tensor(b, dtype=torch.float32)
    x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6)
    idx = sequences(np.zeros(len(b)), 1 if net.family == "temporal" else 0)
    with torch.no_grad():
        return net(x[idx], torch.tensor(rr / 360, dtype=torch.float32)).argmax(1).numpy()


if __name__ == "__main__":
    torch.set_num_threads(2)
    d = np.load(RUN / "dev.npz")
    y, g, pos, beats, rr = [d[k] for k in ("y", "g", "pos", "beats", "rr")]
    _, va = next(folds(y, g, CFG["folds"]))
    nets = {}
    for family in ["cnn", "temporal", "hybrid"]:
        net = BeatNet(family)
        net.load_state_dict(
            torch.load(RUN / f"{family}-weighted-best.pt", map_location="cpu", weights_only=True)
        )
        nets[family] = net.eval()
    cms = {k: np.zeros((2, 4, 4), int) for k in nets}
    for key in np.unique(g[va]):
        m = g == key
        b, r, i, j = detected(key, pos[m])
        for k, net in nets.items():
            cms[k][0] += matrix(y[m][j], predict(net, beats[m], rr[m])[j])
            cms[k][1] += matrix(y[m][j], predict(net, b, r)[i])
    out = {k: dict(aligned=metrics(c[0]), detected=metrics(c[1])) for k, c in cms.items()}
    p = np.load(RUN / "oof.npy")[va]
    out["hgb_fixed_all_aligned"] = metrics(matrix(y[va], (p * CFG["weights"][:3]).argmax(1)))
    save(REPORT / "deep_compare.json", out)
