# Reviewing supraventricular calls offline

Research only. The [queue](results/s-review-queue.csv) ranks existing S calls for inspection. No label changes are applied to the classifier, web or mobile app.

## Two different questions

The [NPR patient table](results/npr-patients.csv) contains 406 scored false S calls on 40 Icentia11k segments at both ±100 and ±150 ms. In 18 segments with zero reference S there were 325 false calls, including 187 on p08500 and 78 on p09882. These are counts. They do not identify the waveform mechanism or locate individual errors.

The archived [CLD events](results/cld-events.csv) and [second sample](results/cld-second-events.csv) provide per-call timing and morphology evidence on other patients. They let us test a review strategy before the two NPR segments are available. The [audit](results/s-review-results.json) uses the **post-CLD** S column. No effect on the 40 NPR segments or on the 32 unused candidates has been measured.

## What the two target records establish

The [count bounds](results/s-target-bounds.json) show that at least **249 of 265** scored false S calls match N references in these segments. Both ±100 ms and ±150 ms yield the same ranges. Each column gives separate extrema, so the upper bounds cannot all be attained together.

| NPR segment | False S | True N called S | True V called S | Extra peaks called S |
|---|---:|---:|---:|---:|
| p08500_s07 | 187 | 175–187 | 0 | 0–12 |
| p09882_s12 | 78 | 62–78 | 0–5 | 0–12 |
| Combined | 265 | 249–265 | 0–5 | 0–12 |

A short check explains the joint lower bound. Of the 406 false S calls across all 40 segments, 383 matched N. The other 38 segments have 141 false S calls. At least seven of those 141 cannot match N. On p06976, 12 false S compete for at most six missed N, and on p09878, two compete for at most one. That leaves at most 134 N matches outside the pair, hence at least 383 − 134 = 249 inside it.

The [integer allocation](../../scripts/s_target_bounds.py) reconciles the complete [NPR matrix](results/npr-results.json) with each segment's reference support, correct calls and false positives. It allocates nonnegative off-diagonal counts for N, S, V and unmatched detections. Missed references cap each patient's available errors. Rejected, referred and undetected beats can consume unused capacity. F has no support or predictions, and Q is excluded from scoring. The solver minimizes and maximizes each count separately and checks feasibility after rounding. These are bounds from the available counts. They do not tell us which peaks were normal or why the classifier called them S.

## Method

The [model](results/s-review-model.json) uses two RR intervals normalized by local rhythm, their total and relative share, distances to the frozen control and ventricular prototypes, and a noise and rhythm variability penalty. Within each recording it also measures S-call density, timing medians and median absolute deviations, median penalty and control distance within ±120 seconds. Future context makes this offline only. Timing and prototype features come from [CLD](cycle_length_disentanglement.md). Patient IDs and annotations are excluded from inference.

The [training script](../../scripts/s_review_train.py) permutes the sorted 715 historical development IDs with seed 42. It reserves 143 patients for calibration and assigns 572 to fitting. The fitted histogram gradient boosting model uses 9,389 calls with positive cycle length and the same scored reference at both tolerances. Weights decrease as the inverse square root of the patient-class count. Each score is a logit, not a calibrated probability. The exported numeric trees are checked against scikit-learn.

The strict cutoff was frozen in `510276e` at 0.1 below the lowest supported S score on calibration patients, capped at zero. It flagged **no calls** in the two historical samples. We then explored a review queue with the same model. Its inclusive cutoff is the lowest score reaching 30% of stable scored false S calls in calibration, with missing cycles ineligible. This analysis is retrospective. The split separates patients for this review model, but earlier research used these cohorts. It does not establish prospective performance.

## Review workload

| Sample at ±100 ms | Reference S | Correct S | False S | Flagged false S | Flagged correct S | Flagged unscored |
|---|---:|---:|---:|---:|---:|---:|
| Calibration, 143 patients | 913 | 572 | 1,097 | 328 | 45 | 97 |
| Historical sample, 36 patients | 843 | 495 | 398 | 88 | 1 | 5 |
| Historical second sample, 24 patients | 10 | 3 | 214 | 54 | 0 | 23 |
| Historical pooled, 60 patients | 853 | 498 | 612 | 142 | 1 | 28 |

The queue flagged 171 of 1,254 S calls. At ±100 ms it captured 142/612 false S calls (23.2%), below the 30% goal. At ±150 ms it captured 142/608 (23.4%). The 142 consist of 138 reference N, three extra detections and one V at both tolerances. The archived Q category includes unknown or uncovered events and contributes no credit. Ten patients contributed flagged false calls. Removing the largest contributor leaves 61. The queue also includes a true S on p04989 at sample 1323640. Automatic suppression would lose this beat and 45 correct calls on calibration at ±100 ms. Keep these cases for manual review.

The [patient sensitivity analysis](results/s-review-sensitivity.json) resamples whole patients 20,000 times with seed 42. At ±100 ms the 2.5th and 97.5th percentiles of the pooled fraction of false calls flagged were 8.3% and 26.1%. Excluding p04989 leaves 61/317 (19.2%). On the 35 historical segments with no reference S the queue flagged 55/249 false calls (22.1%). This subgroup was defined for reporting only. The estimates describe these selected samples.

## Alternative ranking at the same workload

Given the large N contribution, we tested [ranking for confirmed N](results/s-normal-ranking.json) on the historical CLD data. This exploratory comparison reuses the 572 fit patients and the same features. The positive target requires an N match at both tolerances. An unscored call contributes no confirmed match. A histogram gradient boosting model uses seed 42, 80 iterations and inverse square root weighting by patient call count. Each group receives exactly as many review slots as the original queue, with ties resolved in input order.

| Group at ±100 ms | Slots | Original flagged false S | Alternative flagged false S | Original flagged true S | Alternative flagged true S |
|---|---:|---:|---:|---:|---:|
| Calibration | 470 | 328 | 383 | 45 | 53 |
| First historical sample | 94 | 88 | 24 | 1 | 68 |
| Second historical sample | 77 | 54 | 66 | 0 | 0 |

Across the two historical samples the alternative captured only 90 false calls and selected 68 true S, with 13 unscored. We kept the original queue. For the two NPR targets, the next check is to compare local RR, QRS morphology and pre-QRS shape at the actual errors. Reference counts alone cannot validate a rule that turns S into N.

A follow-up [context review experiment](s_context_review.md) tested whether to defer recurrent early calls. On the 60 historical patients all priorities stayed the same. In five rotating groups of development patients the extra rule deferred 1,513 false S calls and zero true S. We retained the original ordering.

## Reproduction

From the repository root with the locked development dependencies, the historical audit needs no downloads of raw signals or deep checkpoints.

```sh
uv run --locked python -m scripts.s_review_train
uv run --locked python -m scripts.s_review_report
uv run --locked python -m scripts.s_review_sensitivity
uv run --locked python -m scripts.s_target_bounds
uv run --locked python -m scripts.s_normal_ranking
uv run --locked python -m pytest -q tests/test_s_review.py tests/test_s_targets.py
```

For the separate NPR investigation, run the following command on a machine with the original `runs/cld-<patient>.npz` and `biovanta-npr/<patient>.npz` caches. The latter directory lives under Python's temporary directory. Both p08500 and p09882 are required. The command creates a new CSV and checks the NPR per-class counts at both tolerances before writing. Use `--all` for exactly the prior 40 segments.

```sh
uv run --locked python -m scripts.s_review_replay --output s-targets.csv
```

For a portable replay, place `cld-p08500.npz`, `cld-p09882.npz`, `p08500.npz` and `p09882.npz` together under the ignored `runs/s-targets/` directory and pass `--cache-dir runs/s-targets`. This route needs no deep checkpoints. Add `--with-signal` to fetch checksum-verified recordings alongside the caches. The optional `qrs_n_fit` and `pre_qrs_n_fit` columns compare centered waveforms against median templates from the same recording. The templates require at least 20 predicted normal anchors with preceding RR between 0.46 and 2 seconds. Missing comparisons stay blank. These columns are descriptive and never affect review scores.

Alternatively, `uv run --locked --group deep python -m scripts.s_review_replay --raw --output s-raw.csv` requires access to the checksum-verified Icentia files and the original frozen research checkpoints including `runs/vft-cnn.pt`. This route adds pre-QRS amplitude, timing and noise from the NPR proxy. These measurements do not directly annotate P waves. Both routes include three preceding and three following RR intervals in seconds on the final detection timeline. Scores transfer only at identical retained S peak times. Empty scores indicate no surviving CLD evidence. Neither target replay was completed in this environment.

Data credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/), [DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952). Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
