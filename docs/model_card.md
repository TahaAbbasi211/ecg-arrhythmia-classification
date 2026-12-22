# HGB 3.1 model card
**Scope** — single-lead heartbeat research, teaching and reproducibility. Excludes diagnosis, triage, treatment, clinical alarms, certification and unattended monitoring.

**Input** — single evenly sampled channel with known rate and units. Portable DSP 3.2 resamples to 360 Hz and applies zero-phase Butterworth filtering, adaptive R-peak detection and amplitude-drop rescue. Each 200-point beat uses 90 pre-R and 110 samples starting at R. The 84 inputs comprise 14 rhythm, 52 morphology, 9 median-template and 9 P/T-region descriptors. Heuristic windows are approximate.

**Training** — 22 MIT-BIH DS1 records, 50,969 aligned non-Q centers before F exclusion. Balanced N/S/V fitting with a maximum of 100 rounds, 15 leaves, learning rate 0.08, minimum 30 samples per leaf and L2 1.0. The portable artifact has 65 rounds of three trees. See [split audit](research/data_leakage_audit.md) and [dataset card](dataset_card.md).

**Outputs** — raw softmax, then normalized multipliers 1/0.25/0.5/0 for N/S/V/F. N includes mapped non-ectopic beats. F cannot win. Scores are uncalibrated. The acquisition heuristic does not establish signal validity.

**Evidence** — matched macro F1 0.708 on conventional DS2, 0.704 on strict DS2 and 0.720 on SVDB. Strict S recall 0.128. [Results and uncertainty](research/patient_independent_results.md) document high subject variation. Other leads, demographics, unusual rhythms and electrode noise may shift performance. No validation on consumer hardware.

**Deployment** — 163,323-byte JSON, Python/NumPy or Dart float64. Full recordings and future timing are required. [Desktop benchmarks](research/inference_benchmarks.md) include interpreter memory. No neural or calibration runtime required.
