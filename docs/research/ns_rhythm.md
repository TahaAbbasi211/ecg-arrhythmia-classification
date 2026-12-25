# Distinguishing N from S after peak confirmation

## Question and scope

Can a dedicated second classifier reduce genuine N beats mislabeled S without losing S sensitivity or N and V performance? The reference is the [S-only confirmation policy](r_confirmation.md) on the original HGB output. Every policy reuses the same peak list. A retained S can become N. A retained N or V cannot change and no rejected event can be restored. Thus this experiment cannot increase S recall, remove extra peaks or recover an S beat previously classified as V. It can reduce false S calls, at the risk of losing true S calls or lowering N precision.

The prespecified primary policy requires all three classifiers to agree that the S score is low. Require higher S precision, no lower S recall or F1, and no loss in N or V precision, recall or F1 with both matched and full counts. Count a tie in S precision as failure to improve. Inspect changes per patient or record as well as pooled estimates. The classifier scores are uncalibrated. All processing is retrospective and offline.

## Inputs and models

| Configuration | Inputs | Design |
|---|---:|---|
| Short | 42 | Existing relative RR features and local context |
| Long | 91 | Short inputs, interval ranks and quantiles, recurrence of interval pairs and time windows |
| Adaptive | 133 | Long inputs, 24 shape descriptors and 18 within-recording ranks and robust deviations |

The [feature extractor](../../src/ns_rhythm.py) computes beat-weighted statistics in centered windows lasting 60, 300 and 900 seconds, using cumulative RR intervals. They include interval variability, proportions of short intervals and abrupt changes. Boundaries truncate the window. Histories reset at the start of each recording or long-term block. Some short features already use whole-recording summaries. The comparison tests the incremental value of longer windows and additional statistics.

The adaptive model standardizes features describing the pre-QRS region and QRS complex against the recording's own medians and median absolute deviations. The method has no access to patient identifiers or annotation labels at inference. The pre-QRS window is a proxy for the P region. No P wave boundaries have been verified. This is adaptation to an unlabeled recording, without retaining a personal profile across visits.

Each model uses 110 histogram boosting iterations, at most 12 leaves, learning rate 0.08, L2 regularization 2, seed 42 and no early stopping. Train on N and S matches from development only. Give each class half of the training weight and each beat a within-class weight proportional to the inverse square root of the patient's class count. For small weighted fits, uniformly repeat training rows to use the same sampled histogram implementation as the full refit. Divide weights by the repetition factor and multiply the minimum leaf count by that factor to preserve the original training mass and the 40-beat leaf minimum. Repeated rows stay in training only. Report original counts throughout.

## Patient separation and operating points

The [development study](results/ns-training.json) uses the 54 DS1 and INCART patients, 97 recordings and four prior patient folds. The N/S specialists and peak verifier are fitted without the held-out patients. For DS1, use the existing fold-specific 100-round HGB predictions. For INCART, use the released 65-round model trained only on DS1. Refit the specialists for replay on 198,718 N and 2,852 S examples from all development subjects.

The [selector](../../scripts/ns_select.py) evaluates 350 combinations of S score ceiling, previous-to-local RR ratio floor and QRS correlation floor. Reject any setting that changes a non-N reference or an unmatched event, or that corrects no errors in either development source. Maximize the smaller fraction of N-to-S errors corrected across the two sources. Break ties by total corrections, then stricter thresholds. The score for agreement is the maximum of the three S scores. Single configurations are secondary. The regular-rhythm control also requires adjacent relative intervals within 10% of the local median and coefficients of variation up to 0.10 and 0.15 over one and five minutes. A separate fixed control requires all scores at most 0.005, previous RR ratio at least 0.9 and QRS correlation at least 0.9.

The [nested evaluation](../../scripts/ns_nested.py) reselects the agreement threshold separately inside each outer split. Three inner folds fit the specialists, a DS1-only HGB reference and the peak verifier on the two remaining partitions. Each pair of held-out folds shares a fit but contributes predictions only to the appropriate inner validation partition. An empty selection retains the original labels. The upstream peak confirmation limits and model family were fixed in earlier development work on this population. Only the new threshold selection is nested.

Four retrospective comparisons reuse strict DS2, SVDB, European ST-T and long-term ECG. Prior errors on these benchmarks motivated the study. They are outside the fitting set and already examined. Cross-database identity is unverified. Only the documented DS2 split excludes known shared subjects with DS1. The [replay](../../scripts/ns_replay.py) reproduces the earlier full confusion matrix separately for each unit before scoring new policies. Prior test outcomes do not enter the threshold search.

## Reproduction

Start from the repository root with the [peak study](r_confirmation.md#reproduction) development arrays, frozen verifier and unlabeled signal caches available. Use Python 3.12. Set one OpenMP and one OpenBLAS thread for the cross-validation jobs. The commands regenerate local intermediates and reports.

```sh
uv run --locked python -m scripts.ns_train
uv run --locked python -m scripts.ns_export
uv run --locked python -m scripts.ns_nested
uv run --locked python -m scripts.ns_select
uv run --locked python -m scripts.ns_replay
uv run --locked python -m scripts.ns_evaluate
uv run --locked python -m scripts.ns_report
```

For offline CSV review, pass one column in mV and a new output file. The result retains each original classification, the peak confirmation outcome and the research decision. The sample command uses the primary policy. It never writes to the app or the production model.

```sh
uv run --locked python -m scripts.ns_compare app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/ns-review.csv
```
