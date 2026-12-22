# Development experiments
From a locked environment with validated local records, run these modules in order. On highly threaded CPUs set OMP_NUM_THREADS=2 and OPENBLAS_NUM_THREADS=1 in your shell.

```sh
uv run python -m scripts.train
uv run python -m scripts.grouped
uv run python -m scripts.classical
uv run python -m scripts.importance
uv run python -m scripts.calibrate
uv run --group deep python -m scripts.deep --family cnn
uv run --group deep python -m scripts.deep --family temporal
uv run --group deep python -m scripts.deep --family hybrid
uv run --group deep python -m scripts.deep_compare
uv run --group edge python -m scripts.edge
```

The first command validates MIT-BIH and emits a new timestamped HGB directory. The second creates runs/dev.npz and runs/oof.npy. Wait for it to finish before classical comparisons. Rebuild both after changes to seeds, features, labels or data. The classical command compares logistic regression and HGB ablations under four patient folds. The [leakage audit](research/data_leakage_audit.md) distinguishes historical OOF from the new nested calculation.

Neural defaults are three epochs, weighted CE, batch 256. Select --loss ce, --loss focal or --augment for the reported CNN ablations. Use --epochs 20 --resume to extend the same experiment. Use --cpu to force CPU. Checkpoints use runs/FAMILY-LOSS[-aug]-last.pt and -best.pt. Preserve prior outputs separately when switching configurations. Default training and reports can vary with libraries and hardware. No deep training on DS2 or SVDB.
