"""Cache prior benchmark signals for retrospective checks of a locked verifier."""

from pathlib import Path
import tempfile
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.evaluate import protocols
from scripts.r_signals import inputs
from scripts.verify_assets import verify
from src import portable, pipeline
from src.datasets import spec, acquire
from src.research import RUN


def replay():
    verify()
    model = pipeline.load_model()
    cache = Path(tempfile.mkdtemp(prefix="biovanta-replay-"))
    (RUN / "r-replay.txt").write_text(str(cache), encoding="utf-8")
    for db in ("mitdb", "svdb", "edb"):
        cfg = spec(db)
        acquire(db, offline=True)
        for key in protocols() if db == "mitdb" else cfg["records"]:
            r = wfdb.rdrecord(str(Path(cfg["path"]) / key))
            lead = r.sig_name.index("MLII") if db == "mitdb" else 0
            signal = portable.sanitize_signal(r.p_signal[:, lead], r.fs)
            values = inputs(portable.to_360hz(signal, r.fs), model)
            np.savez(cache / f"{db}-{key}.npz", start=0, end=r.sig_len, **values)
            print(db, key, flush=True)
        (cache / db).write_text("complete", encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(2):
        replay()
