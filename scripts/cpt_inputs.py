"""Direct waveform inputs for the development native recordings."""

from pathlib import Path
import numpy as np
from scripts.cpt_cache import load, development, stamp as upstream
from scripts.verify_assets import digest
from src.cpt_features import extract
from src.research import RUN

DATA = RUN / "cpt-inputs.npz"
OLD = "peaks patient ref36 ref54 context_ok rhythm context recovery width_ratio support_v support_n valid snr margin usable call shape_n shape_v recovery_v normal_pair".split()


def stamp():
    return ":".join(
        [upstream(), digest(Path("src/cpt_features.py")), digest(Path("scripts/cpt_inputs.py"))]
    )


def inputs(d):
    x, ok = extract(d["x"], float(d["fs"]), d["q"], d["peaks"])
    return dict({name: d[name] for name in OLD}, features=x, ok=ok)


def dataset():
    with np.load(DATA) as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp():
        raise ValueError("Rebuild native development features")
    return d


if __name__ == "__main__":
    rows = [inputs(load(k)) for k in development()]
    np.savez(DATA, **{n: np.concatenate([r[n] for r in rows]) for n in rows[0]}, stamp=stamp())
