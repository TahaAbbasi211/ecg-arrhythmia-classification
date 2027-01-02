# Can RR variability guide S review thresholds?

**Decision. Keep automatic suppression disabled.** The adaptive RR rule left 99.62% of correct S calls unflagged across five development folds. It fell short of 99% in one fold and for nine individual patients. At the same workload it reached more patients with false calls, while ranking by the original score found more errors. A stricter fixed RR cutoff is the strongest candidate here for further review research.

A flag requests inspection. No beat was removed or relabeled. Retention measures the share of **already correct S predictions** left unflagged. It describes the cost of hypothetical suppression and cannot measure sensitivity to all reference S beats.

## Experiment

The [replay](../../scripts/s_rhythm_cutoff.py) reuses the [RR and RR + QRS experiment](s_rr_qrs.md). In each of five rotations, 390 development patients fit the model, 130 calibrate thresholds and 130 enter testing. Each development patient is tested once. A separate historical sample of 41 patients uses majority voting over all five models. These retrospective cohorts informed earlier research. The evaluation does not establish prospective safety.

The [adaptive rule](../../src/s_rhythm_cutoff.py) uses one recording per patient. It takes the median of the available local RR scales at retained S calls in that recording. The [NCV extractor](../../src/ncv_features.py) derives each scale from nearby predicted normal beats using 1.4826 times the median absolute deviation of RR divided by median RR, with a floor of 0.025. This is a summary around candidate beats. It does not represent whole-record heart rate variability.

1. Estimate the two tertile boundaries from training patients with valid evidence, counting each patient once. Assign ties to the lower band. The two boundaries ranged from 0.0265 to 0.0274 and 0.0430 to 0.0463 across the rotations.
2. Within each band, sort the calibration scores of correct S calls separately at ±100 and ±150 ms. For *n* scores take the value at zero-based index floor(*n*/200). Use the smaller of the two limits and flag scores strictly below it. A band with fewer than five patients contributing correct S at either tolerance abstains. Every observed band had at least six.
3. Cap the adaptive limit at the original 1% global cutoff. This prevents adding flags outside the original queue. For comparison, apply the same 0.5% calibration budget once across all bands to get a conservative fixed cutoff.

We chose 0.5% as a buffer because the original 1% calibration rule exceeded 1% on development test patients. This is an exploratory choice. No test annotations set a patient's threshold. The method uses future context and is offline only. Calls with missing evidence remain unflagged and count in the totals.

## Five development folds

At ±100 ms there were 2,613 correct and 5,118 false S predictions. The remaining 2,586 calls were unscored. They consume review slots and earn no credit.

| Score and threshold | Review slots | False S flagged | Correct S flagged | Unscored | Correct S retained | Patients with flagged errors |
|---|---:|---:|---:|---:|---:|---:|
| RR, original fixed | 1,534 | 1,141 | 33 | 360 | 98.74% | 134 |
| RR, conservative fixed | 1,239 | 948 | 15 | 276 | 99.43% | 111 |
| RR, adaptive | 577 | 355 | 10 | 212 | 99.62% | 101 |
| RR, fixed ranking at 577 slots | 577 | 375 | 9 | 193 | 99.66% | 75 |
| RR + QRS, original fixed | 1,145 | 765 | 33 | 347 | 98.74% | 133 |
| RR + QRS, conservative fixed | 973 | 681 | 23 | 269 | 99.12% | 116 |
| RR + QRS, adaptive | 517 | 318 | 17 | 182 | 99.35% | 95 |
| RR + QRS, fixed ranking at 517 slots | 517 | 364 | 14 | 139 | 99.46% | 83 |

The equal-workload comparator takes the lowest original score margins up to the adaptive count within each test fold. Ties follow archived event order. For historical patients it ranks the median of the five original margins. This comparator isolates the effect of changing priorities from the effect of reviewing fewer calls.

**Patient and fold checks.** Among 305 development patients with at least one correct S prediction, nine fell below 99% retention with adaptive RR and 11 with adaptive RR + QRS. In fold 3 both approaches flagged 6 of 392 correct calls. The combined approach also flagged 8 of 458 in fold 0. Conservative fixed RR fell below 99% for 12 patients. No pooled result guarantees protection for an individual patient.

The 95% patient bootstrap intervals for pooled adaptive retention were 99.36–99.85% with RR and 98.81–99.76% with RR + QRS. We resampled all development patients with replacement 5,000 times using seed 42, keeping each patient's calls together and using the fitted decisions unchanged.

## Historical sample

At ±100 ms there were 1,051 false and 139 correct S calls. Only 18 patients contributed correct S calls. No policy in this study flagged any of those 139 calls. A bootstrap on zero observed losses cannot establish that the risk is zero.

| Score | Original fixed errors / slots | Conservative fixed errors / slots | Adaptive errors / slots | Fixed ranking at equal workload |
|---|---:|---:|---:|---:|
| RR | 351 / 388 | 224 / 244 | 51 / 60 | 57 / 60 |
| RR + QRS | 250 / 277 | 216 / 236 | 64 / 72 | 70 / 72 |

At ±150 ms, adaptive RR flagged 353 development and 50 historical errors. Adaptive RR + QRS flagged 316 and 64 respectively. Correct S counts were unchanged. The [results](results/s-rhythm-cutoff.json) include both tolerances, fold checks, calibration counts and source hashes. The [patient table](results/s-rhythm-cutoff-patients.csv) includes patients with zero calls. A blank RR scale means no valid evidence was available.

## Reproduction

Run from the repository root with locked development dependencies. The replay verifies the previous fixed-threshold results before writing the new report.

```sh
uv run --locked python -m scripts.s_rhythm_cutoff
uv run --locked python -m pytest -q tests/test_s_rhythm_cutoff.py
```

Data credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/), [DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952). Icentia derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Research only.
