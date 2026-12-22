# Amplitude experiments
[Results](results/dsp.json) compare classified peaks to the original 60-second samples with 100 ms one-to-one pairing. Multipliers 0.001, 0.01, 0.1, 1, 10, 100, 1000 and 10⁷ preserved every reference match and label.

| Record | After 0.2× second half, classified | Matched | Changed | Matched after rolling RMS |
|---|---:|---:|---:|---:|
|100|74|73|1|72|
|200|81|81|0|80|
|233|101|101|2|100|

A centered two-second RMS divisor removed label changes on surviving pairs but lost one match per sample. Reject this modification. The additional record 100 event also shows why counts alone are insufficient.
