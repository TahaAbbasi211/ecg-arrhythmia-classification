# Do QRS features improve RR-based review of S calls?

**Decision. Keep the existing classifier and review queue.** At the same review workload, adding the QRS template match to RR features captured 13 fewer false S calls in five patient folds and five fewer on the historical sample. Neither paired interval showed a clear advantage. The combined model also flagged 33 of 2,613 correct development calls (1.26%), exceeding the exploratory 1% calibration target.

## Sample and patient separation

The [NCV ledger](results/ncv-events.csv) contains timing and QRS evidence for individual beats. We removed 23 calls that NCV had already changed to V. At both matching tolerances we reconciled the remaining S predictions with the [patient table](results/ncv-patients.csv). This analysis is specific to the output of [NCV](non_compensatory_ventricular.md), before CLD. The later records p03288 and p02862 do not have individual QRS matches in this ledger. The [pre-QRS replay](s_pre_qrs.md) covers those separate cases.

- **Development.** The 650 patients contributed 10,317 S predictions. We permuted sorted patient IDs with seed 42 and split them into five equal groups. In each rotation, 390 patients trained the model, 130 calibrated the threshold and 130 supplied the test predictions. Each patient entered the test set once. The calibration group was the next group in cyclic order.
- **Historical comparison.** A separate 41 patients contributed 1,384 predictions. None entered training or calibration. An event was flagged when at least three of the five fitted models flagged it. This sample has appeared in earlier research.
- **Missing evidence.** The 390 development and 35 historical calls with missing NCV features stayed unflagged and counted in the totals. Patients with zero calls remained in the splits.

The split applies to the new review models. Earlier detection, NCV decisions and feature extraction were already frozen and used some of these patients during development. This is a retrospective offline analysis. It gives no prospective validation of the full pipeline.

## Features and thresholds

The [experiment](../../scripts/s_rr_qrs.py) uses four feature sets from the [NCV extractor](../../src/ncv_features.py). No patient ID, reference label, eligibility flag or earlier decision margin enters the features.

| Model | Input |
|---|---|
| RR | Preceding and following RR divided by local typical RR, their sum and the robust relative RR scale |
| QRS | Best similarity to a local predicted-N template over shifts of up to 24 ms, weighting waveform correlation 70% and slope correlation 30% |
| RR + QRS | Both preceding rows |
| RR + QRS + peers | Also measures agreement with nearby complexes around similar early beats and the best match to a prior V prediction |

The template and RR measurements use local predicted normal beats. Peer selection uses timing information. The QRS-only model receives a single similarity feature. Future beats are required.

All four models use histogram gradient boosting with identical settings. Training requires a scored reference that agrees at ±100 and ±150 ms. The positive class is a correct S call. Weights decrease as the inverse square root of the number of examples for the same patient and binary class.

For each tolerance separately, sort the scores of the valid correct S calls in calibration. For a count of *n*, the cutoff is the score at zero-based index floor(*n*/100). Use the smaller of the two cutoffs. Only lower scores trigger review, which protects ties. The 1% limit is a research choice for calibration. It gives no guarantee on other patients.

## Results with calibrated thresholds

Each flag requests review. A false S is a prediction matched to another scored class or an unmatched detection. Unscored Q calls contribute to the workload and earn no credit. A correct S flagged for review would become a lost true positive if all flags were automatically suppressed.

| Sample and model at ±100 ms | Flags | False S flagged | Share of false S | Correct S flagged | Unscored | Patients with flagged errors |
|---|---:|---:|---:|---:|---:|---:|
| Development, RR | 1,534 | 1,141 | 22.29% | 33 | 360 | 134 |
| Development, QRS | 539 | 289 | 5.65% | 34 | 216 | 114 |
| Development, RR + QRS | 1,145 | 765 | 14.95% | 33 | 347 | 133 |
| Development, RR + QRS + peers | 1,195 | 902 | 17.62% | 26 | 267 | 122 |
| Historical, RR | 388 | 351 | 33.40% | 0 | 37 | 17 |
| Historical, QRS | 32 | 12 | 1.14% | 1 | 19 | 8 |
| Historical, RR + QRS | 277 | 250 | 23.79% | 0 | 27 | 15 |
| Historical, RR + QRS + peers | 139 | 122 | 11.61% | 0 | 17 | 12 |

Of the 765 development errors selected by RR + QRS, 664 matched N, 33 matched V and 68 were extra detections. The 33 correct calls it selected came from 17 patients. Simulating removal of every flag would raise S precision from 33.80% to 37.21% and lower recall from 64.01% to 63.20%. The historical sample contained only 139 correct S predictions. One patient contributed 150 of its 250 flagged errors. Zero observed correct calls flagged there cannot establish safety.

At ±150 ms the combined model flagged 763 of 5,089 development errors and 249 of 1,047 historical errors. Correct S counts were unchanged. The [full results](results/s-rr-qrs.json) include both tolerances, fold calibration counts and source hashes.

## Equal workload

The calibrated models requested different amounts of review. In a follow-up check, we matched the combined model's flag count within each test fold and separately on the historical sample. Each model took its lowest score margins first. Historical ranking used the median margin across five models. Ties follow the archived event order. This comparison uses no evaluation labels to set the budget.

| Model at ±100 ms | Development false / correct / unscored (1,145 slots) | Historical false / correct / unscored (277 slots) |
|---|---:|---:|
| RR | 778 / 30 / 337 | 255 / 0 / 22 |
| QRS | 592 / 114 / 439 | 186 / 28 / 63 |
| RR + QRS | 765 / 33 / 347 | 250 / 0 / 27 |
| RR + QRS + peers | 859 / 24 / 262 | 228 / 1 / 48 |

For RR + QRS minus RR alone, the difference in the fraction of all false S calls selected was −0.25 percentage points on development (95% interval −1.12 to +0.58) and −0.48 on the historical sample (−3.45 to +1.28). The intervals use 5,000 paired whole-patient bootstrap draws with seed 42. They condition on the fitted models and observed flags. Adding peer evidence improved development yield at this workload, but the improvement did not recur on the historical sample.

The [adaptive threshold follow-up](s_rhythm_cutoff.md) compares recording-level RR variability bands with a conservative fixed cutoff and checks retention per patient.

## Reproduction

Run from the root with locked development dependencies. The [patient ledger](results/s-rr-qrs-patients.csv) lists baseline counts and flagged counts for each patient, fold and tolerance. Columns starting with `equal_` use the matched review budget. The combined model is identical in both comparisons.

```sh
uv run --locked python -m scripts.s_rr_qrs
uv run --locked python -m pytest -q tests/test_s_rr_qrs.py
```

Data credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/), [DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952). Icentia derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Research only.
