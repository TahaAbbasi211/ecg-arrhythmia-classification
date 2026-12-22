from threadpoolctl import threadpool_limits
import numpy as np
from src.research import save, development, RUN, REPORT
from src.grouped import nested
from src.metrics import metrics, matrix

if __name__ == "__main__":
    with threadpool_limits(limits=2):
        x, y, g, beats, rr, pos = development()
        RUN.mkdir(exist_ok=True)
        np.savez(RUN / "dev.npz", x=x, y=y, g=g, beats=beats, rr=rr, pos=pos)
        p, selected, folds = nested(x, y, g)
        np.save(RUN / "oof.npy", p)
        save(
            REPORT / "C.json",
            dict(
                folds=folds,
                nested=metrics(matrix(y, selected)),
                fixed=metrics(matrix(y, (p * [1, 0.25, 0.5]).argmax(1))),
            ),
        )
