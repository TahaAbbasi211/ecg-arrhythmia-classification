# Frozen MIT-BIH evaluation

| Protocol | Records | Classified matches excluding Q | Accuracy | Aligned macro F1 | Matched macro F1 (95% CI) | Full macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| [A conventional](results/A.json) |22|49570|94.75%|0.705|0.708 (0.657–0.835)|0.698|
| [B strict](results/B.json) |21|47442|94.59%|0.699|0.704 (0.655–0.830)|0.693|

Removing 202 keeps all training subjects fixed. B matched S precision is 0.349, recall 0.128 and F1 0.188 (95% CI 0.083–0.545). Mean within-patient macro F1 is 0.711. There were 47,576 mapped annotations, 47,691 detections, 47,488 detector matches and 47,649 classified peaks. Of 47,448 classification matches, six were Q. The full matrix adds 127 missed non-Q references and 201 unmatched classified events.

The intervals are wide, particularly for S. [Per-record CSV](results/B.csv) and [metric definitions](evaluation_protocol.md) make concentration and undefined values visible. No prospective validation is implied.
