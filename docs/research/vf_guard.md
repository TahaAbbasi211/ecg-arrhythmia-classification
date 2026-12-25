# Multiclass screening of suspected false S calls

## Protocol

Can a second classifier increase S precision by correcting N beats without moving real S, V, fusion or unmatched events to N? Use the same [peak confirmation](r_confirmation.md) reference as the [N/S study](ns_rhythm.md). Only retained S calls can change to N. No peak locations, suppression flags or V predictions can change. A veto retains the original S, including when that S was wrong. This experiment evaluates offline classification and cannot improve R-peak detection or recover missed S beats.

The primary evaluation requires a strict increase in S precision and no decline in S recall or F1, or any of N and V precision, recall and F1, in matched and full counts separately. Also require no declines on individual units where the metric is defined in both systems. Report all retained labels, including cases with no improvement. Report paired percentile intervals from 2,000 resamples of whole patients or recordings. Compare to the deployed model separately to distinguish the effect of peak confirmation.

## Training and selection

Reuse the [54 development patients](results/vf-training.json) and four disjoint patient folds of DS1 and INCART. Features include 133 recording-adapted rhythm and pre-QRS descriptors plus 43 timing, morphology and signal quality measurements. Recording statistics include future beats and reset at recording or hourly block boundaries. No patient IDs or annotations enter the features.

The five targets are N, S, V, F and X. X combines 11,480 unmatched detections with 13,220 detections on the two channels of muscle and electrode motion noise in the [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/). Unmatched detections can include alignment and reference errors. X is an artifact proxy. The held-out baseline wander recording is a separate stress test. All noise-only files use a fixed digital scale of 1/200. No noisy copies of annotated ECGs were added. Q participates only in reference matching and is excluded from fitting and scoring.

[Training](../../scripts/vf_train.py) samples 50,000 N, 15,000 S, 18,000 V, 7,500 F and 15,000 X within each training partition, sampling without replacement up to the available count and repeating only the shortfall. Validation uses original counts. Histogram gradient boosting uses 85 iterations, 15 leaves, minimum leaf size 35, learning rate 0.1, L2 penalty 2 and seed 42. The class scores are uncalibrated. A full development refit supplies a local numeric JSON model.

The [selection script](../../scripts/vf_freeze.py) compared three pairs of limits on the minimum N score and maximum summed V, F and X score. The pairs were (0.90, 0.02), (0.975, 0.005) and (0.99, 0.001). Require the previous three-model agreement rule to propose the change first. Inspect both its global development thresholds and its prior nested thresholds. Keep only rules that change exclusively true N in both analyses and meet the performance criteria, then maximize nested N corrections. This selection uses development labels, including outer fold outcomes. The nested parent analysis is a development check.

The [frozen primary policy](results/vf-frozen.json) is `cautious` at 0.99 and 0.001. Secondary comparisons cover the two other limits, the previous fixed conservative and short proposals with the middle limits, a standalone model with those limits and both prior controls without screening.

## External protocol

Use the first 12 records in the official RECORDS order from the [Long Term AF Database](https://physionet.org/content/ltafdb/1.0.0/), channel zero, first six hours each in disjoint one-hour blocks. Use atr references, a 100 ms one-to-one matching tolerance and the existing mapping. The [beat table](https://physionet.org/content/ltafdb/1.0.0/tables.shtml) lists the available reference classes. This is a new fixed cohort with record-level resampling. Cross-database identities are unavailable. The four previous cohorts are retrospective. Strict DS2 excludes patient overlap with DS1. EDB uses patient groups, SVDB and LTDB use record groups.

Headers and annotations are checked against the [official file hashes](../../configs/ltafdb.json). Each six-hour waveform prefix has a [local SHA-256 digest](../../configs/ltafdb-6h.json) frozen before scoring. The prefixes came from complete verified files or byte ranges from the public PhysioNet storage service. The prefix digests enable reproducibility and do not verify the omitted portions of partial downloads.
