# False peak confirmation and class S precision

## Protocol before evaluation

The primary comparison uses the unchanged production labels with a final confirmation step restricted to S calls (`base-S`). It can only suppress a call. It does not recompute the RR context or change the N or V predictions. All-labeled-peak suppression and the two previously exported [N/S specialists](p_hybrid.md) with both suppression policies are secondary. Compare each policy with production and with its own classifier without suppression. Report all outcomes. Never choose a production replacement on these results.

* Select thresholds on the 54 DS1 and INCART development patients only. Use their existing four disjoint folds. For each training partition, fit binary HGB classifiers on all detected windows. Matched F and Q are real peaks for this purpose. Target unmatched detections within the project's 100 ms [matching protocol](evaluation_protocol.md). Use timing alone, timing with template correlations and width, or those inputs with local slope, amplitude and energy features.
* Use a common rule for three classifiers. Require zero matched removals across all their held-out development predictions. Select the S rule maximizing the smallest number of extra S calls removed across the classifiers, then the total. For a separate all-label rule maximize removed extras, then the smallest S gain. Apply both rules together for the broader policy. Development labels informed feature and grid design. The estimates on these folds are optimistic.
* Reserve all seven records of the [MIT-BIH Long-Term ECG Database](https://physionet.org/content/ltdb/1.0.0/) for a new test with no annotation decoding before the freeze. This is a separate collection. Patient linkage to other MIT-BIH collections is unverified. Report by record. Use channel zero at 128 Hz and fixed digital scaling by 200 for uncalibrated signals. Divide each entire recording into equal disjoint blocks of at most an hour before resampling to 360 Hz. Reset context at block boundaries. Include endpoint misses. Process unlabeled signals during development.
* Replay the previously inspected strict 21-patient MIT-BIH DS2 split, SVDB and EDB as retrospective stress tests with the original signal lengths. Use documented patient linkage for EDB and records for SVDB. Neither the old tests nor the new test determine thresholds.
* Score the full R-peak list including unclassified endpoints. Require fewer false peaks without increasing misses. Require increased full S precision and no lower S recall or F1. Require no decrease in matched or full N and V precision, recall and F1. Count rejected real beats as misses in the full matrix. Report matched S separately. These are aggregate point estimates. Check individual results and uncertainty separately. Do not equate an unchanged point estimate with proof of noninferiority.

## Implementation and development

The model and thresholds were frozen in `e95fcc8`. The [feature extractor](../../src/r_verify.py) adds 30 variables to 14 timing and 10 width and template features. They include maximum QRS slope, second differences, local and recording-level relative magnitudes and the share of derivative energy near the peak. The signal window contains 90 pre-peak and 110 post-peak samples including the peak. All context is recording-local and uses future beats. This method is offline.

All three [verifiers](../../scripts/r_train.py) use 100 histogram boosting iterations, 15 leaves at most, minimum leaf size 40, learning rate 0.1, L2 regularization 2, seed 42 and no early stopping. The verifiers estimate a ranking score for extra detections. No calibrated risk interpretation is assumed.

| Held-out development windows | Average precision for extra peaks | Extra peaks removed at 0.95 | Real peaks lost at 0.95 |
|---|---:|---:|---:|
| Timing | 0.9241 | 7,213 | 86 |
| Timing, template and width | 0.9620 | 6,356 | 82 |
| All inputs | 0.9909 | 9,524 | 80 |

[Development results](results/r-development.json) include 237,235 windows with 11,480 unmatched predictions. Applying the morphology classifier alone at 0.95 would have discarded 28 N, one S and 51 V references. A second condition on the maximum absolute slope restricts removals. Divide each candidate's slope by the 75th percentile of the slopes in the recording or block.

* **S-only** suppresses an S prediction with shape score at least 0.50 and relative slope at most 0.20.
* **Broad** also suppresses any label if the shape and timing scores both reach 0.95 and relative slope is at most 0.50.

The [grid](../../scripts/r_freeze.py) included 336 settings per rule. The S-only rule removed 1,794 extras on the development baseline and increased full S precision from 25.35% to 33.09%. Broad confirmation removed 7,764 extras with S precision of 33.59%. Neither removed a matched development event. The [manifest](results/r-frozen.json) identifies the two additional JSON models. Their exported scores agreed with scikit-learn to within 1.2e-16 across all development rows.

## Results

**The S-only policy passed on all four datasets.** It suppressed 8,809 unmatched detections and zero matched events. Every matched confusion matrix remained unchanged, as did full N and V precision, recall and F1. S recall stayed fixed. All gains came from rejecting extra detections, so precision on matched beats did not improve. Only the first row is a new test. These results are for offline research and do not establish clinical suitability.

| Dataset | False peaks before / after | Detector misses both | Full S precision before / after | Full S recall both | Full S F1 before / after |
|---|---:|---:|---:|---:|---:|
| [Long-term ECG](results/r-ltdb.json) | 28,693 / 28,073 | 799 | 1.712% / 1.733% | 59.733% | 3.329% / 3.368% |
| [Strict DS2](results/r-mitdb.json) | 203 / 175 | 88 | 33.382% / 34.809% | 12.795% | 18.499% / 18.712% |
| [SVDB](results/r-svdb.json) | 4,174 / 3,629 | 251 | 44.399% / 46.973% | 36.194% | 39.879% / 40.885% |
| [European ST-T](results/r-edb.json) | 72,977 / 65,361 | 5,188 | 2.733% / 4.882% | 43.196% | 5.142% / 8.773% |

The [paired audit](results/r-paired.json) uses 2,000 resamples of whole patients or records with seed 42. The 95% intervals for the change in full S precision in percentage points were approximately 0.00 to 6.10 for long-term ECG, 0.00 to 12.12 for strict DS2, 0.01 to 9.61 for SVDB and 0.59 to 5.96 for European ST-T. Only four of seven long-term records improved, with 609 of the 620 removed peaks in 15814. Gains affected two of 21 DS2 patients, five of 78 SVDB records and 22 of 79 EDB patients. These intervals are descriptive. A small number of records can dominate pooled results.

### Secondary policies

The table gives full S precision. An asterisk marks failure of at least one check relative to production. Each dataset link above contains the nine combinations, including both specialists before suppression, and the reasons for failure relative to both comparators.

| Classifier and policy | Long-term ECG | Strict DS2 | SVDB | European ST-T |
|---|---:|---:|---:|---:|
| Production, broad | 1.735% * | 34.809% | 47.209% | 5.388% |
| RR, S-only | 5.581% * | 33.333% * | 65.442% | 12.958% * |
| RR, broad | 5.601% * | 33.333% * | 66.091% | 16.882% * |
| RR and shape, S-only | 8.006% * | 40.883% * | 63.995% | 11.280% |
| RR and shape, broad | 8.040% * | 40.883% * | 64.447% | 14.134% |

Broad confirmation with production labels reduced false peaks to 130 on DS2, 862 on SVDB and 15,468 on European ST-T with no extra misses. It failed on long-term ECG. The RR-only specialist also lost a real N reference on European ST-T with either suppression policy. No secondary approach passed across all four sets. No new rule was fitted to these outcomes.

### Where false S calls came from

On long-term ECG, the S-only policy removed 620 of 734 unmatched S calls. Correct S calls stayed at 896 of 1,500 references. There were still 49,055 N beats, 1,550 V beats and 95 F beats misclassified as S, plus 114 unmatched S detections. Record 14149 alone accounted for 48,680 N to S errors. It remains in all totals. Removing every remaining unmatched S call while retaining the other labels would give 896 / 51,596 = 1.737% precision. This is a diagnostic upper bound for that single operation. Changing the classifier or recomputing rhythm features changes the bound.

The broad policy dropped 22,645 false peaks on this test. It also dropped one real V beat in 15814, reducing full V recall from 92.076% to 92.074%. The prespecified checks failed despite better full V F1. The two N/S specialists raised S precision further on the long-term set but lowered N precision. They also failed at least one check on strict DS2. Keep these outcomes separate from the primary analysis.

![Paired changes after peak confirmation](results/r-comparison.png)

## Reproduction

Use Python 3.12 from the repository root. Start with the [existing development files and secondary tree exports](p_hybrid.md#reproduction). Install the deep group for the shared development loader. The current research runs use two OpenMP threads and one OpenBLAS thread. Use a single run at a time. Signal preparation creates local temporary directories and records their paths in `runs/r-cache.txt` and `runs/r-replay.txt`. Regenerate the caches when the models or input files change.

```sh
uv run --locked python -m scripts.download_data --dataset ltdb
uv run --locked --group deep python -m scripts.r_train
uv run --locked --group deep python -m scripts.r_freeze
uv run --locked python -m scripts.r_signals
uv run --locked python -m scripts.r_replay
uv run --locked python -m scripts.r_evaluate mitdb svdb ltdb edb
uv run --locked python -m scripts.r_report
```

All inputs to the retrospective runs come from the existing MIT-BIH, SVDB and EDB manifests. The [evaluator](../../scripts/r_evaluate.py) checks historical baseline matrices, assigns references once, counts the endpoints for detector evaluation and pairs classified events separately. When a suppressed peak could share an annotation with a neighbor, it repeats the matching. Otherwise dropping a matched detection adds a miss with the same reference class. Q participates only in matching. Suppression never changes a retained label or interval.

For an offline CSV in mV, keep every proposed label visible alongside both suppression flags. The default uses the original classifier. Optional `--classifier rr_tree` or `--classifier p_tree` selects one of the secondary adjustments. The script uses the app's input quality check and refuses to overwrite an existing output file. The database experiment includes all signals without this screen.

```sh
uv run --locked python -m scripts.r_compare app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/r-review.csv
```
