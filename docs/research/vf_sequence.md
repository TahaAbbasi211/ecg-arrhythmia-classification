# Distinguishing V from F with a 1D CNN and Transformer

**Keep the hybrid in research.** The hybrid reduced combined V/F errors by 19.5% on strict MIT-BIH DS2 and 20.4% on European ST-T. One subject accounted for most or all of each gain. Errors increased on SVDB and long-term ECG. Every original N and S decision from the five-class research model was preserved on all five cohorts.

![Change in pair errors by cohort with five-class and hybrid counts](results/vft-comparison.png)

## Frozen results

Commit `6299e73` records the [decision limits, model hashes and cohorts](results/vft-frozen.json) before replay. The primary rule uses a parent weight of 1, an F-to-V limit of 0.20 and a V-to-F limit of 0.80. No thresholds were changed after replay. Each arrow below goes from the five-class baseline to the hybrid. The two directional columns count errors by reference class.

| Cohort | V labeled F | F labeled V | Total | V F1 (%) | F F1 (%) |
|---|---:|---:|---:|---:|---:|
| [Strict DS2](results/vft-mitdb.json) | 21 → 34 | 61 → 32 | 82 → 66 | 95.46 → 95.81 | 39.86 → 46.00 |
| [European ST-T](results/vft-edb.json) | 7 → 13 | 189 → 143 | 196 → 156 | 68.58 → 69.93 | 4.78 → 11.95 |
| [SVDB](results/vft-svdb.json) | 28 → 51 | 3 → 2 | 31 → 53 | 83.01 → 83.02 | 3.45 → 3.43 |
| [Long-term ECG](results/vft-ltdb.json) | 1,418 → 1,996 | 239 → 240 | 1,657 → 2,236 | 90.63 → 90.14 | 38.62 → 35.08 |
| [Long Term AF](results/vft-ltafdb.json) | 51 → 45 | — | 51 → 45 | 63.00 → 63.41 | No F references |

On strict DS2, F recall rose from 28.94% to 36.43% and precision fell from 64.00% to 62.39%. N F1 remained 97.32% and S F1 remained 18.60%. Preserving S decisions leaves the existing low S recall of 12.07% unresolved. On the 72-hour negative control, total false F calls increased from 427 to 475 despite six fewer V beats called F. Misclassifications of N and S references that were already labeled V can change to F while N and S metrics remain fixed.

The [paired summary](results/vft-summary.json) includes each nonzero change in the combined error count. A negative change favors the hybrid. The 95% bootstrap intervals include zero on both cohorts with improved counts.

| Sampling unit | Fewer errors | Same | More errors | Change and 95% interval |
|---|---:|---:|---:|---:|
| Strict DS2 patient | 3 | 16 | 2 | −16 [−49, +3] |
| European ST-T patient | 1 | 77 | 1 | −40 [−126, +4] |
| SVDB record | 1 | 64 | 13 | +22 [+9, +37] |
| Long-term ECG record | 2 | 2 | 3 | +579 [−464, +1,568] |
| Long Term AF record | 1 | 9 | 2 | −6 [−47, +28] |

Without patient 213 the DS2 reduction is one error. Without e0605 European ST-T has two additional errors. On long-term ECG, records 14184 and 14046 contributed 379 and 239 additional errors. These exclusions describe sensitivity to individual subjects and do not change the reported cohorts.

### Does attention help?

| Combined errors | Baseline | CNN | CNN with hybrid limits | Transformer 42 | Transformer 73 | Hybrid | Unanimous |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strict DS2 | 82 | 81 | 79 | 64 | 65 | 66 | 71 |
| European ST-T | 196 | 148 | 143 | 159 | 148 | 156 | 152 |
| SVDB | 31 | 56 | 46 | 61 | 60 | 53 | 41 |
| Long-term ECG | 1,657 | 2,288 | 1,962 | 4,513 | 2,337 | 2,236 | 1,899 |
| Long Term AF | 51 | 23 | 35 | 51 | 33 | 45 | 36 |

The hybrid beat the CNN under identical decision limits only on strict DS2. Every variant increased errors on SVDB and long-term ECG. On long-term ECG the average precision of the raw hybrid F score among eligible V/F pairs was 0.163, compared with 0.648 for the normalized parent F score. Future work should test whether the model can reject V beats that resemble F across patients. Use development-only examples and reserve new subjects for confirmation.

## Comparison

The baseline is the largest score of the [five-class research model](vf_guard.md) on each classified detection, before peak confirmation. The production N/S/V model has no F output. The sequence model may swap V and F only. It leaves N, S and X calls untouched, including any F beats misclassified into those categories. The [earlier fusion study](fusion.md) used the same five-way comparator for its review flags. No deployment assets are involved.

The primary endpoint is the sum of V labeled F and F labeled V, with each direction reported separately. Require no change to any N or S decision, including per recording, and inspect precision, recall and F1. Also report full V and F metrics to expose changes involving other reference classes. Include missed beats as false negatives and unmatched events as false positives. Q is ignored. Rows of the saved six-by-six matrices use N, S, V, F, excluded Q and unmatched. Columns use N, S, V, F, X and missed. Average precision is conditional on both a V/F reference and a V/F baseline decision.

## Patient separation and models

Use the original 54 development patients in four disjoint folds. Detector-centered waveforms, RR values and unlabeled templates are local to each recording or block. Only matched V and F centers in the training folds supply targets or scaling statistics. Their neighboring beats need no labels. Within each class sample beats with replacement in proportion to the inverse square root of that patient's class count. Assign V and F sampling masses of 0.72 and 0.28. Use 6,144 centers per epoch, eight epochs, 128 centers per batch, AdamW with learning rate 0.002 and weight decay 0.01, gradient clipping at one and gain and noise augmentation. Counts and evaluations always refer to original examples.

The [network](../../src/vf_sequence.py) encodes 96 samples per beat at 360 Hz in two channels, an oriented normalized waveform and its residual from the recording median. Three convolutional layers use 12, 16 and 16 output channels. Each token combines 64 convolutional values with 49 standardized morphology and rhythm descriptors. A 32-dimensional Transformer layer with four heads, a 64-unit feedforward sublayer and learned positions attends to three preceding and three following detections plus the center. Boundary tokens are masked. Sequences never cross recording or block boundaries. Use is offline.

Compare a [CNN without attention](results/vft-cnn.json) with two Transformer runs at seeds [42](results/vft-sequence.json) and [73](results/vft-replicate.json). Both architectures share the current beat descriptors, including interval and recording context. The primary score averages the two Transformer outputs. The CNN is scored with its own limits and again with the hybrid limits. All scores are uncalibrated.

## Selection

The [development predictions](results/vft-development.json) cover 54 subjects from MIT-BIH DS1 and INCART. Training included 23,548 matched V and 627 matched F centers. MIT-BIH 208 supplied 370 of the F centers. Each Transformer has 15,053 parameters and the CNN has 6,285. The five-class baseline made 489 pair errors, the CNN 389 and the hybrid 422. Excluding 208 from scoring gave 287, 192 and 222 respectively. That sensitivity check leaves 208 in the training folds where it was originally present.

A secondary unanimity rule only accepts changes proposed by both Transformer runs and the CNN, each at its own development limits. All other cases retain the parent label.

The [selector](../../scripts/vft_freeze.py) adds a weighted five-class log F/V score ratio to the network logit. A high combined score switches a V to F and a low one switches an F to V. Keep the parent label in between. Search fixed grids of lower limits, upper limits and parent weights. In the pooled development predictions and a sensitivity analysis excluding record 208 from scoring, reject settings that increase either directional error count or decrease V or F F1. Maximize the smaller relative reduction in pair errors, then summed reductions, pooled F F1 and the gap between thresholds. The zero-change setting is available. Report selection results as optimistic because they use the same held-out predictions for selection and scoring.

[Replay](../../scripts/vft_evaluate.py) uses strict DS2, SVDB, European ST-T, long-term ECG and a 72-hour Long Term AF negative control. These are previously examined cohorts outside training. Only strict DS2 explicitly excludes known shared subjects with DS1. Identity across databases is unverified. Use paired resampling of whole patients on strict DS2 and European ST-T and whole records elsewhere. Percentile intervals from 2,000 draws describe fixed predictions. Omit resamples without the relevant reference class when estimating F1 differences. No F recall estimate is possible on Long Term AF.

## Reproduction and checks

Use Python 3.12 with the [fusion study inputs and caches](fusion.md#reproduction-and-checks) available locally. Run in a separate checkout to preserve the archived results. Each training command produces four held-out folds and a development-only refit. The original run used CPU PyTorch 2.15.0. Training writes the weights and predictions to the ignored `runs` directory. Freeze again after a refit to record its file hashes. The input commands write temporary blocks and local indexes.

```sh
uv run --locked --group deep python -m scripts.vft_train cnn
uv run --locked --group deep python -m scripts.vft_train sequence
uv run --locked --group deep python -m scripts.vft_train replicate
uv run --locked python -m scripts.vft_freeze
uv run --locked python -m scripts.vft_inputs mitdb
uv run --locked python -m scripts.vft_inputs svdb
uv run --locked python -m scripts.vft_inputs edb
uv run --locked python -m scripts.vft_inputs ltdb
uv run --locked python -m scripts.vft_inputs ltafdb
uv run --locked --group deep python -m scripts.vft_evaluate mitdb svdb edb ltdb ltafdb
uv run --locked python -m scripts.vft_report
```

The [input builder](../../scripts/vft_inputs.py) checks historical production matrices. Replay verifies the five-class F counts against the prior study and checks every change against the V/F restriction. The [report](../../scripts/vft_report.py) reconstructs each model's per-unit matrices and verifies full and matched N and S precision, recall and F1. Regenerating the report alone requires only the archived JSON and default development environment.

The [offline CSV tool](../../scripts/vft_review.py) keeps the production, five-class, CNN and hybrid labels side by side. The final column is the combined F score and is blank outside the eligible pair. Use a new output file.

```sh
uv run --locked --group deep python -m scripts.vft_review app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/vft-review.csv
```

The sample produced 73 events with no hybrid changes. MIT-BIH 213, SVDB 873 and European ST-T e0605 produced 16,308 classified events, 1,254 eligible scores and 94 hybrid changes. All peak positions, research labels and combined scores agreed exactly with cached inference on those three records.
