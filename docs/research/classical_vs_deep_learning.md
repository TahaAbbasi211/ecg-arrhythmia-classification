# Same-fold comparison
All entries use 13,336 aligned beats of the first grouped DS1 validation fold. Neural checkpoints were selected on this fold, so scores represent development performance. The classical comparator is the fold refit with fixed multipliers, distinct from the shipped model trained on all DS1.

| Candidate | Macro F1 | S precision | S recall | Parameters | State bytes | CPU ms per 128 |
|---|---:|---:|---:|---:|---:|---:|
| [Refit HGB](results/deep_compare.json) |0.801|0.407|0.603|—|—|—|
| [CNN](results/cnn-weighted.json) |0.645|0.086|0.518|6267|33280|4.95|
| [Temporal](results/temporal-weighted.json) |0.629|0.078|0.652|12667|61425|15.56|
| [Hybrid](results/hybrid-weighted.json) |0.603|0.052|0.525|6273|33367|4.19|

For 13,308 common matched centers, switching from annotation to detector windows reduced macro F1 from 0.647 to 0.637, 0.631 to 0.627 and 0.605 to 0.526 respectively. Detector replay also changes RR context and filter boundary handling. Calibration diagnostics exclude F. [Training curves](results/temporal-weighted.svg) show only a short run. Temporal recall came with many false S calls.
