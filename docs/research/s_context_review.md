# Does local timing help prioritize S review?

**Decision: keep the [original research queue](s_review.md).** The context rule changed no priorities on the 60 historical patients. When we refit the review model on rotating groups, it repeatedly sent false S calls to the second tier. No changes were made to beat labels, automatic suppression, deployment assets or the app.

## Why test a second tier?

On the 143 calibration patients, the original queue contained 45 correctly identified S beats. Two patients accounted for 42 of them. A low model score could occur repeatedly in a short rhythm episode. We tested whether neighboring calls could identify such episodes and set them aside for a separate review. Every flagged call remains available. A correctly labeled S in the queue is a review cost, not a classification error.

The [rule](../../src/s_review_context.py) operates on the original offline CLD features. Context spans 120 seconds on either side within the same recording. The selected rule requires all of the following.

- At least 12 other retained S calls within that window.
- Median coupling above zero and no more than 0.75 times the local RR interval.
- Median absolute deviation of the following normalized interval of at least 0.05.
- Median distance to the CLD control prototypes no greater than 0.5.

The original S queue must already include the beat and its cycle length must be positive. The rule has no patient identifier or annotation input. It cannot run causally because the window includes future calls.

## Calibration and transfer

Commit `2934098` saved the [grid and selection](results/s-context-frozen.json) before the context replay on the two historical samples. These samples had already been studied. The grid was designed after examining calibration outcomes.

The [calibration script](../../scripts/s_context_calibrate.py) considers 81 combinations. Each must keep at least 90% of the original queued false S calls in tier one and at least 90% of the patients with those errors represented, separately at ±100 and ±150 ms. Among eligible combinations, it maximizes the smaller count of deferred true S at the two tolerances. Ties favor fewer deferred false S and then grid order. The score-only comparison takes the lowest original S scores at the same first-tier workload.

| Sample and priority method | First-tier calls | False S | True S | Unscored | Patients with false S in tier one |
|---|---:|---:|---:|---:|---:|
| Calibration, original | 470 | 328 | 45 | 97 | 42 |
| Calibration, context | 396 | 297 | 7 | 92 | 42 |
| Calibration, score only | 396 | 279 | 43 | 74 | 30 |
| Calibration, omit each patient during rule selection | 410 | 287 | 29 | 94 | 42 |
| Historical 36 + 24, original or context | 171 | 142 | 1 | 28 | 10 |

The table holds at both tolerances. The [deferred calls](results/s-context-queue.csv) are all from calibration. Omitting one calibration patient changed the selected rule in 5 of 143 runs. These omissions refit only the context rule, leaving the upstream queue cutoff fixed. The resulting 287/328 false calls retained fell below the 90% target. See the [complete audit](results/s-context-results.json).

## Five rotating patient groups

The [stress test](../../scripts/s_context_crossfit.py) partitions the 715 historical development patients by permuting sorted IDs with seed 42. Each of five groups of 143 is evaluated once. The next group in cyclic order calibrates the queue and rule, and the other 429 patients fit the S estimator. Patients without any S calls remain in the split. Each of the 14,089 retained CLD calls gets one evaluation. Only the S review stages are refitted. CLD features remain frozen and the original grid design used some of these patients. This is a retrospective sensitivity check.

Each fit targets 30% of stable calibration false calls for review. An unchanged queue is included as a fallback candidate. Three folds selected that fallback. The score-only comparison matches the context workload within each fold.

| Pooled workload at ±100 ms | Calls | False S | True S | Unscored | Patients with flagged false S |
|---|---:|---:|---:|---:|---:|
| Original queue | 4,295 | 3,719 | 84 | 492 | 165 |
| Context first tier | 2,775 | 2,206 | 84 | 485 | 164 |
| Score only | 2,775 | 2,426 | 56 | 293 | 105 |

At both tolerances the second tier contained 1,513 false calls, all matching N, plus seven unscored events and zero true S. Only nine patients contributed the deferred errors. Two accounted for 1,102 of them. At ±100 ms, patient coverage remained high (164/165), but first-tier error retention fell to 59.3% (2,206/3,719). Score ordering captured more false calls at equal workload while reaching fewer patients. [Fold-level results](results/s-context-crossfit.json) include both tolerances.

The [two-recording audit](s_context_cases.md) traces all 1,102 deferred errors on p03288 and p02862 through the rule and compares review by density with review by score on other patients.

## Reproduction

Run from the repository root with the locked development dependencies.

```sh
uv run --locked python -m scripts.s_context_calibrate
uv run --locked python -m scripts.s_context_report
uv run --locked python -m scripts.s_context_crossfit
uv run --locked python -m pytest -q tests/test_s_context.py
```

These commands use archived CLD events. The two NPR target segments still need [signal or cache replay](s_review.md#reproduction). None of the 32 unused candidates entered this analysis.

Data credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/), [DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952). Icentia derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Research only.
