from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import subprocess
import platform
import numpy as np
from threadpoolctl import threadpool_limits
from src import portable
from src.datasets import validate, spec
from src.research import CFG, RUN, fit, save, development


def train():
    validate("mitdb")
    x, y, g, *_ = development()
    with threadpool_limits(2):
        model = fit(x, y)
        artifact = portable.export_hgb(model, CFG["weights"], decimals=CFG["decimals"])
        check = x[::47]
        pred = np.array([portable.hgb_predict_proba(artifact, row)[:3] for row in check])
        delta = float(abs(model.predict_proba(check) - pred).max())
        if delta > 1e-5:
            raise ValueError(delta)
    stamp = datetime.now(timezone.utc)
    path = RUN / stamp.strftime("hgb-%Y%m%dT%H%M%S%f")
    save(path / "model.json", artifact)
    save(
        path / "experiment.json",
        dict(
            id=path.name,
            utc=stamp.isoformat(),
            config=CFG,
            records=np.unique(g),
            beats=len(y),
            dataset=spec("mitdb")["version"],
            sha256=hashlib.sha256((path / "model.json").read_bytes()).hexdigest(),
            git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            python=platform.python_version(),
            dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
            versions={k: version(k) for k in ["numpy", "scipy", "wfdb", "scikit-learn"]},
            max_export_error=delta,
        ),
    )
    print(path, delta)
    return path


if __name__ == "__main__":
    train()
