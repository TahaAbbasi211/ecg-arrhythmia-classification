# Multi-resolution V/F training and domain generalization

**Keep the verifier in research.** Compared with the mixture, V/F errors fell by three on SVDB and 82 on long-term ECG. Strict DS2 lost two correct F predictions. Every original five-class N and S decision and the corresponding full and matched precision, recall and F1 stayed fixed in all five cohorts. The deployed model remains unchanged.

![Corrected V and lost F decisions by cohort](results/vfr-comparison.png)

## Frozen results

Commit `4877130` fixed all settings before replay. [Paired results](results/vfr-summary.json) use 2,000 bootstrap draws over patients on strict DS2 and European ST-T, records elsewhere. Intervals describe changes in total pair errors with fixed predictions. A negative difference favors the verifier. Arrows run from the previous mixture to the verifier.

| Cohort | V labeled F | F labeled V | Combined | Change (95% interval) | V F1 (%) | F F1 (%) |
|---|---:|---:|---:|---:|---:|---:|
| [SVDB](results/vfr-svdb.json) | 25 → 22 | 3 → 3 | 28 → 25 | −3 [−7, 0] | 83.01 → 83.02 | 3.67 → 3.85 |
| [Long-term ECG](results/vfr-ltdb.json) | 1,385 → 1,301 | 248 → 250 | 1,633 → 1,551 | −82 [−228, −3] | 90.64 → 90.71 | 38.63 → 39.18 |
| [Strict DS2](results/vfr-mitdb.json) | 35 → 35 | 35 → 37 | 70 → 72 | +2 [0, +5] | 95.74 → 95.69 | 45.25 → 44.81 |
| [European ST-T](results/vfr-edb.json) | 10 → 10 | 159 → 159 | 169 → 169 | 0 [0, 0] | 69.31 → 69.27 | 10.10 → 10.17 |
| [Long Term AF](results/vfr-ltafdb.json) | 51 → 45 | — | 51 → 45 | −6 [−16, 0] | 62.99 → 63.05 | No F references |

SVDB records 870, 873 and 888 improved by one error each. No other record changed its pair count. Only two of 23 reference F beats were recognized. F precision rose from 2.33% to 2.47%, while recall stayed at 8.70%.

Four of seven long-term ECG records improved, three were unchanged and none worsened in total. Record 15814 contributed 74 of the 82 net corrections. Excluding it leaves eight fewer errors. F precision rose from 37.50% to 38.62% and recall fell from 39.82% to 39.75%. Two true F beats became V, one on 14046 and one on 15814.

On strict DS2, subjects 210 and 213 each lost a correct F. On European ST-T, seven N beats already called F were reassigned to V. This changes V and F precision without changing N metrics or the pair count. On the AF control, false F labels across all reference classes fell from 425 to 416.

### Transfer and controls

Average precision (AP) below measures the raw F ranking on matched V/F centers. Each source experiment tests on the named source after training only on the other. The 128 Hz column is simulated from the same held-out beats. The earlier mixture plays no role in this ranking.

| Configuration | Four-fold AP | Four-fold AP at 128 Hz | MIT-BIH AP | MIT-BIH at 128 Hz | INCART AP | INCART at 128 Hz |
|---|---:|---:|---:|---:|---:|---:|
| Full, seed 42 | .567 | .547 | .736 | .728 | .289 | .304 |
| Full, seed 73 | .479 | .462 | .617 | .607 | .248 | .263 |
| Original resolution, seed 42 | .552 | .529 | .627 | .627 | .334 | .341 |
| No alignment or consistency, seed 42 | .468 | .450 | .735 | .730 | .285 | .299 |

Multi-resolution training helped transfer to MIT-BIH at seed 42 and hurt transfer to INCART. The size of the seed effect limits conclusions. Alignment needs two training sources, so only the consistency penalty could contribute to the single-source training runs. Replay AP in each cohort's JSON instead restricts the comparison to cases with eligible V/F calls and V/F references.

| Pair errors | Seed 42 | Seed 73 | Original resolution | No penalties | Both seeds | No parent odds | Stricter | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVDB | 25 | 25 | 27 | 25 | 25 | 26 | 28 | 25 |
| Long-term ECG | 1,562 | 1,549 | 1,552 | 1,538 | 1,551 | 1,530 | 1,628 | 1,542 |
| Strict DS2 | 73 | 72 | 69 | 72 | 72 | 70 | 70 | 72 |
| European ST-T | 171 | 169 | 173 | 171 | 169 | 169 | 169 | 169 |
| Long Term AF | 39 | 43 | 36 | 42 | 45 | 39 | 51 | 44 |

Removing the parent odds gave 103 fewer errors than the mixture on long-term ECG but lost six true F beats. The stricter rule lost no true F on the target cohorts and corrected only five V on long-term ECG. At seed 42, removing the penalties reduced long-term pair errors by 24 and reduced F labeled V from 290 to 273. The controls do not establish that domain alignment caused the improvements. No control was promoted after replay.

## Protocol

The [previous mixture](vf_moe.md) required a deterministic guard on 128 Hz data. Keep that comparator and ask whether a new verifier can reduce V labeled F plus F labeled V, particularly on SVDB and long-term ECG. Report both directions, V and F metrics, and the negative control. Require identical N and S decisions and metrics per unit. Evaluate the original mixture on the same detector blocks before applying the verifier. These five previously examined cohorts are outside training. Identity across sources is unverified. Only the strict MIT-BIH split explicitly excludes known shared subjects with DS1.

### Signals and grouping

[Training](../../scripts/vfr_train.py) reuses the four patient folds of DS1 and INCART. The 54 development subjects include 47 with matched V or F centers, supplying 23,548 V and 627 F. Fifty subjects have at least one matched center or eligible call. Score the union of those centers and the five-class V/F calls. Only matched V and F contribute to model fitting. Four patient-disjoint validation folds, two experiments holding out an entire source, and one refit for each of four configurations give 28 fits.

The [network](../../src/vf_multirate.py) takes prefiltered 200-sample detector windows on the 360 Hz grid. For development, create additional views at 250, 180 and 128 Hz with polyphase antialias filtering, then linearly interpolate to the original grid. Recompute the oriented waveform, residual from the unlabeled recording median and eight morphology descriptors in each view. Retain the original 14 RR features. Use a central 96-sample crop and a wider 192-sample crop pooled by two for four channels. Two convolutions with group normalization and a 24-dimensional embedding give 7,297 parameters per network. Fit descriptor scaling statistics on training examples only.

These are simulations on already filtered windows. Neither resampling nor augmentation changes detector locations or timing. The input signal for real replay has already passed through the original preprocessing at its native rate. Use the resulting window directly and recompute the new local features once. No reference annotations enter inference.

### Training and transfer

For eight epochs use 4,096 centers in batches of 128, the earlier patient and class weighting and hard V mining after epochs two and five. Pair each center with one randomly selected lower-resolution view, adding independent gain and noise to both. Use AdamW with learning rate 0.002, weight decay 0.01 and gradient norm clipping at one. Add to binary cross entropy 0.75 times mean squared score disagreement between views and 0.25 times a class-conditional penalty on differences between the two sources' embedding means and covariances. Skip a class if either source has fewer than two examples in a batch. For transfer from a single training source only consistency remains active.

The complete [seed 42](results/vfr-full.json) and [seed 73](results/vfr-replicate.json) fits are compared with [original-resolution training](results/vfr-single.json) retaining both penalties on two augmented original views and [multi-resolution training without either penalty](results/vfr-plain.json) at seed 42. The first control retains both temporal crops. The final refits verify checkpoint round trips against all selected original windows.

### Frozen decisions

The [selector](../../scripts/vfr_freeze.py) used development predictions only. It adds a weighted five-class log F/V ratio to each verifier logit and requires both seeds to support a change. Search 13 lower limits, eight upper limits and three weights, with endpoints zero and one disabling changes in that direction. In each of four development views reject increases in either error direction or decreases in V or F F1 relative to the mixture. Maximize the minimum reduction in pair errors, then total reductions, unchanged region width and parent weight. Prior expert scores remain fixed. The simulated 128 Hz view also activates the previous rate guard. The original mixture gate was fitted on these development patients, making selection scores optimistic.

Of 312 combinations, 112 qualified. The [frozen rule](results/vfr-frozen.json) converts an existing mixture F to V only when both combined F scores are at most 0.05, with parent weight 1. It cannot add any new F labels. Compare each individual checkpoint under the same limits, the mean of both raw primary scores, a tenfold stricter lower limit and a control omitting the parent odds. No cohort-specific selection. The [development report](results/vfr-development.json) gives 416 to 413 errors on original inputs and 440 to 431 on the simulated 128 Hz view. The single-resolution control produced 405 and 416 respectively.

## Reproduction

Use Python 3.12 with the [mixture study data, local checkpoints and caches](vf_moe.md#reproduction). Training used CPU PyTorch 2.15.0. Use a separate checkout if preserving the archived reports. Run the report alone with the default development environment to reconstruct the comparisons from JSON.

```sh
uv run --locked --group deep python -m scripts.vfr_train full replicate single plain
uv run --locked python -m scripts.vfr_freeze
uv run --locked --group deep python -m scripts.vfr_evaluate svdb ltdb mitdb edb ltafdb
uv run --locked python -m scripts.vfr_report
uv run --locked --group deep python -m pytest -q tests/test_vfr.py
uv run --locked --group deep python -m scripts.vft_review app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/vfr-review.csv --multirate
```

[Replay](../../scripts/vfr_evaluate.py) verifies the checkpoints, block hashes, strict DS2 split and per-unit mixture matrices. The [report](../../scripts/vfr_report.py) reconstructs each comparison, including N and S metrics. The [offline CSV tool](../../scripts/vft_review.py) adds the multi-resolution decision and two uncalibrated combined F scores, blank outside eligible calls. Use an unused output path. The sample retained all 14 earlier columns on 73 events. Portable and cached paths matched exactly on 9,357 events and 1,620 eligible score pairs across SVDB 855 and 873 and the first block of long-term 14184. This check included one changed label.
