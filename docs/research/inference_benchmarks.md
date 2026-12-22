# Desktop timing
[Raw measurements](results/benchmark.json) use a 10 s warm-up and three repetitions on Windows with concurrent tasks. Repeat or crop the 60 s record 100 sample. Use wall time in ms. Import timing always parses the original minute. Portable time includes quality, filtering, detection and classification. It excludes file read and model load.

| Seconds | Load | Scalar classifier | Batch classifier | Portable | Process high-water bytes (median) |
|---:|---:|---:|---:|---:|---:|
|10|23.41|3.73|40.42|71.86|190509056|
|30|20.80|12.09|46.85|172.11|190545920|
|60|20.79|22.86|51.18|309.18|191729664|
|300|17.23|100.48|60.20|1392.77|201809920|
|1800|19.50|698.78|205.91|8662.50|262053888|

The scalar and batch columns take precomputed features. Zero weighted class changes. Memory includes the interpreter, research imports and retained arrays and is cumulative across cases. No Android performance inference is possible from these results. The original 60 s median of 304.14 ms and the new 309.18 ms differ little relative to run-to-run variation.
