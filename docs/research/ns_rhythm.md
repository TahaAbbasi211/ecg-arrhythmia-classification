# Distinguishing N from S after peak confirmation

## Question and scope

**Decision — retain the existing model.** None of the six policies improved S precision on every benchmark while preserving S recall and all N and V metrics. The fixed conservative control corrected 3,161 N beats without losing any true S across the four replays. It made no changes on strict DS2 and reduced N precision and F1 on long-term record 15814.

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

## Development results

Average precision on held-out N and S matches measures ranking before the correction rule. It excludes other classes, unmatched detections and missed beats. The short model ranked highest on DS1 and the adaptive model on INCART. Adding longer windows alone reduced average precision on both.

| Model | DS1 average precision | INCART average precision | DS1 N errors corrected at selection | INCART N errors corrected at selection |
|---|---:|---:|---:|---:|
| Short | 0.5855 | 0.7732 | 15 | 964 |
| Long | 0.5652 | 0.5402 | 35 | 1,165 |
| Adaptive | 0.5620 | 0.7860 | 31 | 1,239 |

The [development search](results/ns-selection.json) chose a maximum score of 0.05, RR ratio of at least 0.90 and correlation of at least 0.75 for agreement. It corrected 27 of 572 DS1 errors and 1,061 of 2,647 INCART errors. The search used these same labels to exclude candidate thresholds that lost any true S, so the resulting 40.61% S precision is optimistic.

In the [nested analysis](results/ns-nested.json), the selected score ceiling varied from 0.02 to 0.40. The rule corrected 909 N beats in 19 patients, moved three unmatched calls to N and lost one true S in INCART patient 12. Full S precision rose from 33.089% to 39.158% and F1 from 44.288% to 49.402%. S recall fell from 66.942% to 66.908%. Full N F1 rose from 97.715% to 97.949% overall but fell for DS1 record 207. Full V F1 stayed at 76.266%. This failed the recall requirement.

## Retrospective results

Commit `6754250` fixed the [six policies and model hashes](results/ns-frozen.json) before scoring. The baseline counts matched the previous study for all 196 recordings grouped into 185 units. The table uses full counts, including missed beats and unmatched classified events. Corrections count genuine N beats that had been labeled S.

| Dataset | Units | Reference S precision | Primary S precision | N corrected | True S lost | Fixed control S precision | N corrected by control |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strict DS2 | 21 patients | 34.809% | 35.023% | 4 | 0 | 34.809% | 0 |
| SVDB | 78 records | 46.973% | 54.578% | 1,313 | 4 | 49.056% | 399 |
| European ST-T | 79 patients | 4.882% | 6.324% | 2,220 | 1 | 5.409% | 943 |
| Long-term ECG | 7 records | 1.733% | 2.234% | 11,255 | 0 | 1.796% | 1,819 |

![Paired changes in S precision by cohort](results/ns-comparison.png)

The [paired audit](results/ns-summary.json) uses 2,000 resamples of whole patients or records with the same draw for both systems. The percentile intervals describe the evaluated predictions and omit uncertainty from refitting. Per-unit losses compare metrics defined in both systems.

* **Strict DS2** passed the primary pooled checks. All four improvements came from 219 and 222. The paired interval for the precision gain spans 0.000 to 0.504 percentage points. S recall stayed at 12.795%.
* **SVDB** lost four true S in 867. That record and 848 supplied 1,269 of 1,313 corrections. S recall fell from 36.194% to 36.162%.
* **European ST-T** lost one true S in e0106. S recall fell from 43.196% to 43.105%. Full N precision declined for e0106 and e0305.
* **Long-term ECG** gained 11,236 of its 11,255 corrections from 14149. In 15814, the primary rule moved 255 V and 81 F beats previously mislabeled S to N. Pooled N precision fell from 98.846% to 98.808%. The predicted V column and true V support stayed fixed, so all V metrics were unchanged across every policy.

The fixed control preserved pooled N and V metrics and S recall in every replay. Its long-term corrections included 1,815 in 14149 and four in 15814. Seven F beats in 15814 also moved from S to N. In that record N precision fell from 95.9073% to 95.8995% and N F1 from 91.5737% to 91.5725%. No peaks were added or suppressed by any N/S rule.

The [full replay](results/ns-replay.json) includes matched and full checks for every policy. Short lost one S on European ST-T. Long and adaptive lost 17 and 24 S respectively on SVDB and one each on European ST-T. Regular left strict DS2 and long-term ECG unchanged and reduced matched N precision on European ST-T. No policy was adjusted after replay. A future study should train with V, F and unmatched detections as explicit reasons to retain the original label, then test on fresh subjects.

## Implementation checks

[JSON model scores](results/ns-exports.json) agreed with scikit-learn within 2.23 × 10⁻¹⁶ over 237,235 examples per model. The portable and cached paths gave identical peak indices, original labels, confirmation status and primary decisions across all 6,501 classified events from MIT-BIH records 219, 222 and 232. The sample CSV produced 73 labels with no changes.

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
