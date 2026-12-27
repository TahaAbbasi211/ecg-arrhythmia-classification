"""Log N neighbours for every original seed, before any simulated answer is supplied."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from scripts.dc_study import DB, SOURCE, single_record, models
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.change_review import neighbours
from src.temporal_fusion import features
from src.research import REPORT, RUN, save


def supplement(d, r):
    b, x, segment, base, y = [d[k] for k in ("b", "x", "segment", "base", "y")]
    ids = np.array(r["pool"]["ids"], int)
    np.testing.assert_array_equal(y[ids], r["answers"])
    np.testing.assert_array_equal(base[ids], r["pool"]["base"])
    wave = np.vstack([features(b[segment == k], x[segment == k])[:, :32] for k in np.unique(segment)])
    near = neighbours(r["pool"], base, wave)
    selected = sorted({i for group in near.values() for i in group})
    return dict(near=near, answers={str(i): int(y[i]) for i in selected})


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        output = {}
        for db in ("svdb", "mitdb", "ltdb", "nsrdb_trim", "ltafdb", DB):
            records = {}
            for key, r in read("dc-" + db)["records"].items():
                if db == DB:
                    d = single_record(key, json.loads(SOURCE.read_text())[key], models()[0])
                    records[key] = supplement(d, r)
                else:
                    with np.load(RUN / "mt" / db / (key + ".npz")) as d:
                        records[key] = supplement(d, r)
            output[db] = dict(parent=digest(REPORT / f"dc-{db}.json"), records=records)
            print(db, len(records), flush=True)
        save(REPORT / "dc-neighbours.json", output)
