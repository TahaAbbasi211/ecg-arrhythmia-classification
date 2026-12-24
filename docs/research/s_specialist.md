# Preserving V decisions while improving S recognition

**Research only.** Both stages use the existing detector, the original HGB class weights and the same eligible events. A separate classifier can change N to S or S to N. Every V prediction stays fixed, including errors. This protects the entire V confusion row's true-positive count and the entire V prediction column. It also leaves S beats already called V beyond the reach of this approach.

## What counts as improvement

Require higher pooled S F1 and nondecreasing S recall. For both N and V require nondecreasing precision, recall and F1, with no tolerance for a decrease. Check the [matched and full definitions](evaluation_protocol.md) separately, including missed and extra beats in the full matrix. Retain all patients, unmatched predictions and fusion errors. Missing class metrics cannot pass. These descriptive comparisons do not establish noninferiority or uniform gains across individuals.

Use balanced training weights, seed 42, [DS1](results/s-development.json) only. HGB development refits use the [100-round recipe](../../configs/baseline.json) and aligned training beats. The binary classifiers train on matched N and S detections only, including detections where HGB might ultimately choose V. Features come from all classified detections independently within each recording. Neither the annotations nor the reference rhythm sequence define the recording context. Whole-record statistics and future intervals preclude causal use.

## First experiment

The timing model uses 11 existing relative interval features and 31 new ones. Compare the current intervals with the recording median and upper quantile of smoothed intervals. Measure local dispersion, interval jumps, and timing changes over 5, 15 and 61 beats, plus eight intervals on each side. The wider variant adds 12 distribution features. Morphology variants also include template comparisons and regional descriptors.

False S predictions in DS1 were frequent in highly irregular sequences. An experimental multiplier penalizes excessive median relative changes over 31 beats. The score is divided by one plus 20 times the positive excess above 0.04, using the absolute interval difference divided by the sum. This exploratory heuristic can suppress genuine irregular S sequences. It is not a calibrated probability.

The [screen](results/s-development.json) compares ten single configurations and nine averages, both with and without this multiplier, across 45 thresholds. The table shows selected development scores using the multiplier. It reports pooled full S F1. The four-fold and five-fold splits reuse the same 22 subjects. Scores are optimistic because the screen also selected thresholds, features and model family.

| Configuration | Four folds | Five folds |
|---|---:|---:|
| HGB reference | 0.368 | 0.360 |
| Logistic, timing and morphology | 0.684 | 0.688 |
| Random forest, timing only | 0.688 | 0.686 |
| Binary HGB, timing only | 0.691 | 0.688 |
| Extra Trees, wider timing | 0.743 | 0.739 |
| Extra Trees, 48 trees | 0.775 | 0.775 |
| Extra Trees, 96 trees | 0.782 | 0.777 |
| Mean of 48-tree and 96-tree models | 0.787 | 0.787 |

The smaller of the two full S F1 values determined the winner among qualifying candidates. Ties favor higher mean full S F1 then fewer models. The [frozen choice](../../configs/s-specialist.json) uses threshold 0.54. The numeric forest export matched both fitted classifiers within 1e-12 on 51,295 detected windows. [Artifact fingerprint](results/s-freeze.json) and decision rule were committed in `bd5ccf2` before scoring B and D.

### Why full substitution was rejected

Compare the frozen deployed 65-round HGB against the same HGB with all non-V decisions delegated to the specialist. The reference confusion matrices matched their historical counterparts for each recording. Values below use matched beats. Intervals use 2,000 paired resamples of patients for B and records for D. They summarize test composition conditional on fitted predictions.

| Set | S F1 before / after | N F1 before / after | V F1 both | 95% interval for S F1 change |
|---|---:|---:|---:|---:|
| [B, 21 independent patients](results/s-B.json) | 0.188 / 0.073 | 0.971 / 0.959 | 0.952 | −0.403 to +0.054 |
| [D, 78 SVDB recordings](results/s-D.json) | 0.411 / 0.492 | 0.957 / 0.964 | 0.793 | −0.138 to +0.328 |

On B, N misclassified as S increased from 402 to 1,282. One record alone contributed 1,035 such errors. True S calls dropped from 228 to 116. On D, true S calls rose from 4,415 to 4,983. The primary failure rules out deployment. All records contributed to the results. B and D were not reused for alternative model selection or threshold adjustment.

## Bounded second opinion

Keep N decisions when the weighted S score divided by the sum of weighted N and S scores falls below a lower bound. Keep S decisions when this ratio exceeds an upper bound. Inside these limits, use the rhythm model's score. Retain all V decisions. Refit HGB and both binary estimators on three inner patient folds for each of four outer partitions. Select among 60 combinations by full S F1 within the constraints. Fall back to the baseline if none qualify. Only the operating limits are nested. The family and features were already explored on DS1.

| DS1 evaluation | Matched S F1 before / after | Full S F1 before / after | Matched N F1 before / after | V F1 both, matched |
|---|---:|---:|---:|---:|
| [Nested](results/s-nested.json) | 0.384 / 0.552 | 0.368 / 0.533 | 0.978 / 0.982 | 0.866 |
| [10 s](results/s-10s.json) | 0.358 / 0.470 | 0.322 / 0.417 | 0.977 / 0.980 | 0.866 |
| [60 s](results/s-60s.json) | 0.390 / 0.537 | 0.373 / 0.514 | 0.978 / 0.982 | 0.880 |
| [300 s](results/s-300s.json) | 0.382 / 0.552 | 0.367 / 0.532 | 0.978 / 0.983 | 0.864 |
| [Leave one out, 65 rounds](results/s-lopo-65.json) | 0.363 / 0.514 | 0.350 / 0.498 | 0.978 / 0.983 | 0.891 |
| [Leave one out, 100 rounds](results/s-lopo-100.json) | 0.370 / 0.491 | 0.353 / 0.473 | 0.978 / 0.982 | 0.888 |

Nested matched S precision rose from 0.369 to 0.647 and recall from 0.400 to 0.481. The paired patient interval for S F1 change was +0.068 to +0.278. Among 16 subjects with matched S references, S F1 increased for nine, fell for two and stayed equal for five. Mean S F1 across those subjects rose from 0.472 to 0.556. All 22 subjects contributed to the pooled precision calculation. Matched N F1 fell for five individuals. Confidence intervals exclude variation from retraining, split choice and model search.

For the duration check, segment the first 30 minutes per DS1 subject into nonoverlapping clips. Restart filtering, detection and feature extraction on every clip. Use each subject's original outer partition and its inner-selected limits. These are repeated measurements on DS1. Boundary omissions explain part of the end-to-end loss at short durations.

For leave-one-patient-out sensitivity, hold out each of the 22 patients in turn. Use fixed decision limits selected using DS1, so this check does not provide an independent estimate of threshold selection. Compare the 65th and 100th boosting stages of each refit. Both **fail** the stricter gate on full N precision. It changed from 0.979334 to 0.979161 at 65 rounds and from 0.978708 to 0.978415 at 100 rounds. The 65-round refit is a proxy for the deployment recipe.

### Secondary DS1 sensitivity screen

The [secondary search](results/s-robust.json) examined 360 sets of limits using the existing four-fold and both leave-one-patient-out predictions. Require all three comparisons to pass, then maximize the lowest full S F1. Of 176 qualifying settings the selected one lowers the floor for considering an N to S change from 0.05 to 0.01. The upper bound stays 0.95 and the rhythm threshold stays 0.50. This was an exploratory search after the leave-one-out precision loss, so the numbers below describe selection data.

| DS1 comparison | S F1 before / after | N F1 before / after | V F1 both | Full S F1 before / after |
|---|---:|---:|---:|---:|
| Four folds | 0.384 / 0.590 | 0.978 / 0.982 | 0.866 | 0.368 / 0.572 |
| Leave one out, 65 rounds | 0.363 / 0.557 | 0.978 / 0.984 | 0.891 | 0.350 / 0.541 |
| Leave one out, 100 rounds | 0.370 / 0.524 | 0.978 / 0.983 | 0.888 | 0.353 / 0.506 |

### Fresh external evaluation

The [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/) provides 75 half-hour recordings from 32 Holter records. Use lead II, resample from 257 Hz and verify every waveform, header and annotation file against the [pinned checksums](../../configs/incartdb.json). Group recordings by patient identifiers from the headers. Neither stage used INCART for fitting. The primary decision rule was recorded in `49b94fd` and the secondary one in `a9c6458` while acquisition was ongoing, before aggregate scores were available. The comparison uses the original exported HGB and one frozen pair of forests. This retrospective database does not establish prospective performance.

All 225 input files matched the manifest. The two comparisons include 174,928 matched classifications from all 75 recordings. With the existing MIT-BIH mapping, 32 lowercase n, one B and 12 plus symbols fall outside the reference map. Six Q events participate in pairing only. There were 1,960 mapped S annotations and 1,940 matched S references.

| Decision rule | S precision | S recall | S F1 | N F1 | V F1 | Full S F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0.341 | 0.814 | 0.480 | 0.981 | 0.917 | 0.368 |
| [Primary](results/s-incart.json) | 0.246 | 0.442 | 0.316 | 0.980 | 0.917 | 0.261 |
| [Secondary](results/s-incart-robust.json) | 0.193 | 0.444 | 0.269 | 0.977 | 0.917 | 0.228 |

**Neither candidate passed.** The primary adjustment reduced N to S errors by 324 but lost 721 true S calls. One patient contributed 1,111 matched S beats and 698 of the net lost true S calls. Among the 19 patients with matched S references, nine improved, nine declined and one stayed equal. Mean patient S F1 decreased from 0.289 to 0.256. The 95% paired intervals for the pooled change in S F1 were −0.392 to +0.083 for the primary and −0.430 to +0.035 for the secondary setting. The direction of the population effect remains uncertain.

![Matched S and N F1 changes with paired intervals](results/s-comparison.png)

The [paired summary](results/s-paired.json) shows patient or recording averages where the class has reference support. All subjects contribute to pooled counts, including false positives on subjects with no S reference. The chart separates full replacement on B and D from bounded changes on INCART. The DS1 leave-one-out rows show the original limits. The secondary DS1 search is reported separately above.

## Decision

Keep the deployed model unchanged. Limiting the binary specialist to uncertain decisions did not guarantee preserved sensitivity. V preservation also prevents recovery of any S beats initially predicted V. Future work should prioritize development data from more patients with sustained S sequences, measure patient-level error concentration and reserve a new independent population before another comparison. All three external comparisons here are now historical evidence.

## Reproduction

Run in the repository root with the locked development dependencies and verified MIT-BIH and SVDB files. INCART is an optional additional download of about 833 MB. The default pipeline still uses the original three databases. Rerunning the experiments writes local intermediates under runs/ and regenerates the corresponding research reports. Use a clean checkout and keep each run's intermediate files together.

```sh
uv sync --locked
uv run --locked python -m scripts.s_data
uv run --locked python -m scripts.s_study --folds 4
uv run --locked python -m scripts.s_study --folds 5
uv run --locked python -m scripts.s_study --folds 4 --extra
uv run --locked python -m scripts.s_study --folds 5 --extra
uv run --locked python -m scripts.s_select
uv run --locked python -m scripts.s_freeze
uv run --locked python -m scripts.s_validate
uv run --locked python -m scripts.s_nested
uv run --locked python -m scripts.s_guard
uv run --locked python -m scripts.s_duration
uv run --locked python -m scripts.s_leave_one_out
uv run --locked python -m scripts.s_robust
uv run --locked python -m scripts.download_data --dataset incartdb
uv run --locked python -m scripts.s_incart
uv run --locked python -m scripts.s_incart --robust
uv run --locked python -m scripts.s_report
```

With the frozen numeric archive available locally, compare a single CSV lead in mV. Select a new output file. Append `--robust` to test the secondary rule. Peaks are indices on the resampled 360 Hz grid. Both labels are for offline research only. This command leaves the application assets unchanged.

```sh
uv run --locked python -m scripts.s_compare app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/comparison.csv
```

## Follow-up with additional training patients

The [pre-QRS CNN and RR study](p_hybrid.md) moves INCART into development and reserves the European ST-T Database for an independent test. Its validation estimates apply to a different training population.
