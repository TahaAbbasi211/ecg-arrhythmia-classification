# Multiclass screening of suspected false S calls

**Decision — retain the deployed model.** Screening improved S precision over peak confirmation in the new cohort and three of the four retrospective cohorts. It did not improve strict DS2. No measured N or V precision, recall or F1 declined and no true S was lost with the primary rule. Direct fusion recognition remains weak.

![Change in full S precision and N corrections after multiclass screening](results/vf-comparison.png)

## Results

Commit `a40b3dc` locked the classifier, limits and evaluation plan before scoring. The table shows full S precision. Compare the screened column to peak confirmation to isolate the effect of the complete N/S correction stage. The previous unscreened agreement model is a separate research comparator. Values include unmatched classified detections and missed reference beats.

| Cohort | Deployed | Peak confirmation | Previous agreement | Screened agreement | N corrected | Units changed |
|---|---:|---:|---:|---:|---:|---:|
| [Long Term AF](results/vf-ltafdb.json) | 26.893% | 44.646% | 54.188% | 48.635% | 1,217 | 7/12 |
| [Strict DS2](results/vf-mitdb.json) | 33.382% | 34.809% | 35.023% | 34.809% | 0 | 0/21 |
| [SVDB](results/vf-svdb.json) | 44.399% | 46.973% | 54.578% | 51.886% | 890 | 6/78 |
| [European ST-T](results/vf-edb.json) | 2.733% | 4.882% | 6.324% | 5.797% | 1,529 | 14/79 |
| [Long-term ECG](results/vf-ltdb.json) | 1.712% | 1.733% | 2.234% | 2.030% | 7,574 | 1/7 |

### New 72-hour test

The primary rule retained all 6,625 true positive S detections and corrected 1,217 of 7,832 N beats mislabeled S. The [paired analysis](results/vf-summary.json) estimates a gain of 3.989 percentage points over peak confirmation with a record bootstrap 95% interval of 0.797 to 8.306 points. Seven records contributed, with 665 corrections from record 10. The interval omits uncertainty from refitting and selecting the policy.

| Full metric | Peak confirmation | Screened agreement |
|---|---:|---:|
| S recall | 54.002% | 54.002% |
| S F1 | 48.880% | 51.178% |
| N precision | 97.460% | 97.469% |
| N recall | 96.337% | 96.710% |
| N F1 | 96.895% | 97.088% |
| V precision | 20.148% | 20.148% |
| V recall | 84.819% | 84.819% |
| V F1 | 32.562% | 32.562% |

On these records the previous agreement model made 2,613 correct changes without a loss. Screening withheld 1,396 of those corrections. Its benefit was avoiding errors in prior cohorts. The standalone multiclass rule reached 56.484% S precision on the new records but lost four true S and reduced N metrics on individual records. No threshold was changed after scoring. There were no F references in the new sample, so it provides no estimate of fusion performance.

### Retrospective error audit

The primary rule blocked the previous agreement model's changes to four true S in SVDB and one in European ST-T. It also blocked all 255 V and 81 F transfers from S to N on record 15814. Those beats remain misclassified as S. The rule withheld all four valid corrections in strict DS2, where S recall remained 12.795%. In long-term ECG all improvements came from 14149 and the paired interval included zero. Four unmatched calls on that record moved to N and remain false detections. No peaks were deleted by the multiclass stage.

The five cohorts together had 11,210 N corrections and four transfers of unmatched events. No patient or recording had a measured decline in N or V precision, recall or F1, relative to either peak confirmation or raw deployment. The checks cover defined metrics only. The primary method trades some attainable S precision for protection against erroneous relabeling. It still leaves substantial false positives in both European ST-T and long-term ECG.

### Recognition and noise

The [development matrices](results/vf-development.json) give the following top-score results on classified detections from held-out patients before peak confirmation. These results measure the specialist directly. They differ from the final system metrics, which include missed references.

| Target | Correct / support | Recall | Average precision |
|---|---:|---:|---:|
| V | 21,969 / 23,548 | 93.3% | 0.9732 |
| F | 76 / 627 | 12.1% | 0.0831 |
| Unmatched X | 10,339 / 11,480 | 90.1% | 0.9690 |

Of the 627 F beats, 255 received N and 287 received V as the largest score. Only three F examples reached the retained S subset in development. On long-term ECG the classifier gave F the largest score for only three of 95 retained S calls with fusion references. The combined veto can preserve the original label even when the most likely class is incorrect. A useful follow-up would independently assess fusion recognition with more patients contributing annotated F beats.

On the [held-out baseline wander recording](results/vf-noise.json), 8,139 of 8,148 detections received X as their largest score. Six received V and three N. None met the primary N acceptance limits. This stress test covers a single noise recording and does not establish performance on mixed ECG and noise.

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

## Reproduction

Use the [N/S study prerequisites and caches](ns_rhythm.md#reproduction), the local NSTDB files and Python 3.12. The download command retrieves complete files for the fixed 12-record subset. Evaluation reads only the first six hours. Model weights stay in the ignored runs directory. Regenerating the training and selection reports overwrites local copies, so use a separate checkout when comparing against the archived results.

```sh
uv run --locked python -m scripts.download_data --dataset ltafdb
uv run --locked python -m scripts.vf_train
uv run --locked python -m scripts.vf_freeze
uv run --locked python -m scripts.vf_data mitdb svdb edb ltdb ltafdb
uv run --locked python -m scripts.vf_evaluate mitdb svdb edb ltdb ltafdb noise
uv run --locked python -m scripts.vf_report
```

The [offline CSV tool](../../scripts/vf_compare.py) expects a single lead in mV and a new output file. It preserves the deployed result, peak filter outcome, previous proposal and screened label. Five uncalibrated scores appear only on retained S rows.

```sh
uv run --locked python -m scripts.vf_compare app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/vf-review.csv
```

All 73 sample classifications were unchanged. On SVDB 848 and MIT-BIH 222 the portable path matched cached indices and labels on all 6,726 events and all available scores within 1e-12. The [JSON export](results/vf-training.json) matched scikit-learn over 237,235 examples with maximum absolute error below 2.23e-16. The replay confirmed both historical N/S comparators against archived pooled matrices and changes in every unit. The summary checks counts against deployed and confirmed references separately.
