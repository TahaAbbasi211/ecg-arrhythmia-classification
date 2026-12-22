import numpy as np
import wfdb
from src.datasets import spec
from src.quality import assess
from src.research import REPORT, save
from scripts.train_v3 import DS1

if __name__ == "__main__":
    results = {}
    for db, keys in [("mitdb", DS1), ("nstdb", spec("nstdb")["records"])]:
        for key in keys:
            r = wfdb.rdrecord(f"{spec(db)['path']}/{key}")
            q = assess(r.p_signal[:, 0], r.fs)
            q["windows"] = len(q["windows"])
            results[str(key)] = q
    for key in ["100", "200", "233"]:
        x = np.loadtxt(f"app/samples/record_{key}.csv", skiprows=1, usecols=-1, delimiter=",")
        results["sample" + key] = assess(x, 360)
    save(REPORT / "quality.json", results)
