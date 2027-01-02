# Pre-QRS differences among N and S matches

**Keep the review queue unchanged.** In the archived morphology bank, the pre-QRS difference from the local normal template was larger for the S group in 51.6% of patient pairs, counting ties as half. The bootstrap interval includes 50%. The archived features provide little support for a threshold on this measurement alone.

**Scope.** We compared patient summaries from existing recordings. The raw signals were unavailable for the separate beat-level replay. There are no new waveform measurements for the [1,102 deferred errors](s_context_cases.md) in this report.

## What was measured

The [SPV feature extractor](../../src/spv_features.py) aligns each beat by local slope energy. It compares its waveform with a median template from nearby predicted N beats, scaling by QRS amplitude. The pre-QRS residual is the standard deviation of the difference from 216 to 92 ms before the aligned center. A larger value indicates less resemblance. The QRS control uses one minus the correlation between the beat and the local template. Timing error, noise and the preceding T wave can affect the pre-QRS interval. No independent P-wave annotations are available.

The [CLD bank](results/cld-frozen.json) stores up to three centers per donor after quality filtering and clustering. The [analysis](../../scripts/s_pre_qrs.py) restores the original linear scales for these two coordinates and takes the median across each patient's centers. This gives each patient one vote regardless of episode length. Centers summarize selected beats across the recording. The archive does not retain membership of individual peaks in the centers.

We grouped the 499 control donors by [S predictions](results/cld-events.csv) with the same N or S reference at both ±100 and ±150 ms. In 171 patients all such calls matched N, and in 104 all matched S. We excluded 224 patients with both types from the contrast because their centers cannot be assigned a single reference. Group labels describe only these calls. They do not describe the patient's entire recording.

## How well did the two groups separate?

| Donors | N group | S group | Median pre-QRS residual, N / S | Probability of larger S residual (95% interval) | Probability of larger S QRS mismatch |
|---|---:|---:|---:|---:|---:|
| All single-group donors | 171 | 104 | 0.03653 / 0.03766 | 51.6% (44.5–58.4%) | 46.8% |
| Excluding p03288 and p02862 | 169 | 104 | 0.03653 / 0.03766 | 51.6% (44.3–58.6%) | 46.5% |
| At least five stable calls | 73 | 21 | 0.03354 / 0.03874 | 59.2% (46.2–71.8%) | 47.7% |

Each comparison considers every pair with one donor per group. The interval uses the 2.5th and 97.5th percentiles of 5,000 within-group patient bootstrap replicates with seed 42. The last row uses the original groups with a minimum call count, independent of the exclusion in row two. These retrospective results do not estimate beat-level classification accuracy. [Full results and source hashes](results/s-pre-qrs.json).

The two target recordings had similar QRS correlations to their local templates (0.988 and 0.984), while their pre-QRS residuals fell on opposite sides of the N group median (0.02946 and 0.04185). A single low-residual cutoff would therefore need to account for substantial variation even within these two cases.

## Beat-level comparison ready for replay

The [peak list](results/s-pre-qrs-peaks.csv) identifies the deferred N matches by refitting the two relevant patient rotations and checking the archived rules, counts and endpoint peaks. The comparison group contains every retained S call in development that matched S at both tolerances and had at least 24 other retained S calls within ±120 seconds. These 61 correct S calls came from three mixed donors. The comparison is exploratory and the two groups differ by patient as well as by label.

| WFDB stem | Reference | Queries |
|---|---|---:|
| p03288_s03 | N | 684 |
| p02862_s02 | N | 418 |
| p00837_s04 | S | 13 |
| p08334_s00 | S | 21 |
| p10886_s00 | S | 27 |

The [raw replay](../../scripts/s_pre_qrs_replay.py) checks the source hashes for each header, signal and annotation file and checks reference proximity at ±100 ms. It keeps the archived reference assignment. It uses reference N beats as anchors for a descriptive comparison, so the resulting measurements cannot be used directly at inference time. The archive used predicted N anchors.

Anchors must be more than 150 ms away from every retained S call, with preceding RR within 25% of the local typical interval. After window and noise checks, the comparison uses up to 32 anchors on each side within ±120 seconds. Fewer than 20 anchors, an unusable query window or a flat template leave the measurements blank with a reason. The output preserves every query. A synthetic WFDB test exercises the file and signal processing path.

A separate [RR and QRS comparison](s_rr_qrs.md) uses individual beat measurements available in the earlier NCV cohort.

## Reproduction

From the repository root, reproduce the archive comparison and the selected peaks without downloading recordings.

```sh
uv run --locked python -m scripts.s_pre_qrs
uv run --locked python -m pytest -q tests/test_s_pre_qrs.py
```

For raw replay, put the five sets of `.hea`, `.dat` and `.atr` files in `runs/s-pre-qrs/` or preserve their original directory structure under it. The output must be a new file.

```sh
uv run --locked python -m scripts.s_pre_qrs_replay --root runs/s-pre-qrs --output pre-qrs.csv
```

Alternatively, use `--download` in place of `--root runs/s-pre-qrs` to fetch the same five segments from the configured PhysioNet sources. No deep checkpoints are required. No reserved patients or deployment artifacts enter this analysis.

Data credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/), [DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952). Icentia derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Research only.
