"""Recreate the earlier negative control. No fusion labels occur in these 72 hours."""

from pathlib import Path
import tempfile
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.r_signals import inputs
from scripts.vf_data import verified_prefixes, HOURS
from src import portable, pipeline
from src.datasets import spec
from src.research import RUN
from scripts.train_v3 import fast_filtfilt_sos


def prepare():
    cfg = spec("ltafdb")
    folder = RUN / "fusion-af"
    folder.mkdir(exist_ok=True)
    model = pipeline.load_model()
    width = 3600 * cfg["fs"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        verified_prefixes(cfg, root)
        for key in cfg["records"]:
            for i in range(HOURS):
                start = i * width
                r = wfdb.rdrecord(str(root / key), sampfrom=start, sampto=start + width, channels=[0])
                if r.fs != cfg["fs"] or r.sig_len != width:
                    raise ValueError("Invalid block")
                signal = portable.to_360hz(portable.sanitize_signal(r.p_signal[:, 0], r.fs), r.fs)
                values = inputs(signal, model)
                xf = fast_filtfilt_sos(pipeline._load_sos()[0], signal)
                peaks = values["peaks"][values["index"]]
                b = xf[peaks[:, None] + np.arange(-90, 110)].astype("float32")
                np.savez(folder / f"{key}-{i}.npz", start=start, end=start + width, b=b, **values)
            print(key, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        prepare()
