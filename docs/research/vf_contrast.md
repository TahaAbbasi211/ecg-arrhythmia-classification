# Contrastive V/F classification across patients

**Retain the deployed classifier.** The contrastive agreement rule reduced V/F errors on both target cohorts. Most of the gain reversed regressions of the prior hybrid. Relative to the five-class baseline the gains were small and their paired intervals included zero. On strict DS2 and European ST-T the previous hybrid still made fewer errors. No N or S decision changed.

![Five-class, hybrid and contrastive V/F errors on SVDB and long-term ECG](results/vfc-comparison.png)

## Results

Commit `687c686` fixed the models, rules and comparator hashes before replay. [Paired results](results/vfc-summary.json) include changes for every unit. Errors below count V labeled F plus F labeled V. The final two columns give full F1 for the new model only.

| Cohort | Five-class | Prior hybrid | Agreement | V F1 | F F1 |
|---|---:|---:|---:|---:|---:|
| [SVDB](results/vfc-svdb.json) | 31 | 53 | 28 | 83.01% | 3.67% |
| [Long-term ECG](results/vfc-ltdb.json) | 1,657 | 2,236 | 1,638 | 90.64% | 38.72% |
| [Strict DS2](results/vfc-mitdb.json) | 82 | 66 | 82 | 95.47% | 39.79% |
| [European ST-T](results/vfc-edb.json) | 196 | 156 | 193 | 68.50% | 5.55% |
| [Long Term AF](results/vfc-ltafdb.json) | 51 | 45 | 51 | 62.99% | No F references |

On SVDB, the hybrid made 51 V-as-F and 2 F-as-V errors. The new rule made 25 and 3. Against the five-class baseline it corrected five V calls and introduced two errors on V. Only 2 of 23 true F beats were detected, compared with 3 for the hybrid. F precision was 2.33% and recall was 8.70%. Fewer pair errors do not establish reliable F recognition.

On long-term ECG the hybrid made 1,996 V-as-F and 240 F-as-V errors. The new rule made 1,397 and 241. Compared with the five-class baseline, the new rule corrected 104 V and 7 F calls and introduced 83 errors on V and 9 on F. F precision rose from 37.21% to 37.47% and recall fell from 40.13% to 40.06%.

Strict DS2 lost 15 of its previous 16 net corrections on patient 213 alone. European ST-T had 38 additional pair errors on e0605 compared with the hybrid. On the AF control, false F calls from all reference classes totaled 427 for the five-class model, 475 for the hybrid and 425 for agreement.

### Concentration and uncertainty

Negative differences favor agreement. Intervals use 2,000 paired bootstrap draws over patients on strict DS2 and European ST-T and over records elsewhere. They describe the fixed predictions and exclude training and selection uncertainty. Endpoints are rounded to whole errors.

| Cohort | Change vs five-class (95% interval) | Change vs hybrid (95% interval) | Fewer / same / more vs five-class |
|---|---:|---:|---:|
| SVDB | −3 [−13, +3] | −25 [−40, −12] | 2 / 74 / 2 |
| Long-term ECG | −19 [−195, +152] | −598 [−1,439, +280] | 3 / 1 / 3 |
| Strict DS2 | 0 [−3, +3] | +16 [−2, +49] | 1 / 19 / 1 |
| European ST-T | −3 [−12, +3] | +37 [−4, +116] | 1 / 77 / 1 |
| Long Term AF | 0 [0, 0] | +6 [−28, +47] | 0 / 12 / 0 |

Compared with the hybrid, 14 SVDB records improved and none worsened. Four long-term ECG records improved and two worsened. Relative to five-class, dropping SVDB 864 reverses the three-error gain to a one-error loss. Dropping long-term record 14134 reverses the 19-error gain to a 45-error loss. All records remain in the main analysis.

### Contribution of each method

| Combined errors | Seed 42 | Seed 73 | No extra normalization | No mining | No contrastive loss | Only F to V | Cautious F to V |
|---|---:|---:|---:|---:|---:|---:|---:|
| SVDB | 27 | 30 | 26 | 33 | 29 | 26 | 28 |
| Long-term ECG | 1,349 | 1,765 | 1,607 | 1,894 | 1,468 | 1,562 | 1,646 |
| Strict DS2 | 84 | 80 | 79 | 79 | 80 | 81 | 81 |
| European ST-T | 195 | 178 | 188 | 157 | 191 | 197 | 196 |
| Long Term AF | 49 | 53 | 40 | 56 | 44 | 51 | 51 |

Compare the three ablations with seed 42. Removing hard-negative mining increased errors most on both target cohorts. Removing contrastive loss also increased errors on both. Removing additional normalization improved SVDB by one error and worsened long-term ECG by 258. These are single-seed comparisons. Seed 42 made 416 fewer pair errors than seed 73 on long-term ECG but missed more F as V (328 versus 232). The one-way control made fewer total errors than agreement on both targets but increased F-as-V errors on long-term ECG to 248. We retained the original primary rule and did not select a seed or threshold after replay.

## Study design

The earlier [CNN and Transformer](vf_sequence.md) increased V beats labeled F on SVDB and long-term ECG. Both cohorts informed this question. All five replay cohorts have been examined before. Treat results as retrospective. Compare the new classifier against the prior hybrid and independently against the five-class research classifier that supplies its inputs. The deployed N/S/V classifier remains separate.

The primary endpoint is total V labeled F plus F labeled V. Seek reductions on SVDB and long-term ECG against both comparators. Inspect both directions, F precision and recall and full V and F F1. Require identical N and S predictions and metrics for every unit. Check strict MIT-BIH DS2, European ST-T and a Long Term AF negative control for regressions. Use the same detector, alignment, recording blocks, full denominators and exclusions as the earlier study. The strict split excludes patient overlap through the repository mapping. Identity across sources cannot be independently established.

## Training

The [encoder](../../src/vf_contrast.py) has 15,837 parameters. It combines two convolutional layers over the 96-sample oriented waveform and residual with 68 timing and morphology descriptors and their 68 recording-relative counterparts. Additional normalization subtracts the recording median and divides by the interquartile range divided by 1.349, with a floor of 5% of the absolute median plus 0.0001. Apply inverse hyperbolic sine and clip at ±5. Each recording or long-term block uses only its own unlabeled signal. This offline method uses future context. Fit the subsequent global means and scales only on training centers.

Use [four patient-held-out folds](../../scripts/vfc_train.py) over the 54 DS1 and INCART development subjects. All 54 contribute validation predictions. Only 47 have eligible training centers, supplying 23,548 matched V and 627 matched F for the final refit. Record 208 accounts for 370 of the F centers. The two complete fits use seeds [42](results/vfc-full.json) and [73](results/vfc-replicate.json). Each runs ten epochs with 4,096 sampled centers per epoch and batches of 128. Use the earlier patient and class weighting, gain and noise augmentation, AdamW at 0.002 with weight decay 0.01 and gradient norm clipping at one.

- Add supervised contrastive loss at weight 0.12 and temperature 0.15 to binary cross entropy. The normalized 24-dimensional embeddings use same-class positives from other patients and all opposite-class negatives. Skip anchors without a valid positive.
- After epochs 2, 5 and 8 score only the training V examples with the current network. Allocate half the V sampling mass to their highest-scoring decile. The other half covers all training V. These scores are in-sample training signals.
- Repeat seed 42 without [additional local normalization](results/vfc-global_only.json), without [mining](results/vfc-random_only.json) and without [contrastive loss](results/vfc-bce_only.json), changing one factor at a time. The first control retains the original recording-local waveform preprocessing.

## Frozen decisions

The [selector](../../scripts/vfc_freeze.py) searched 49 limit pairs on development predictions only. Add the parent log F/V ratio to each network logit. Both networks must support a switch. For pooled predictions and again excluding record 208 from scoring, reject any increase in either error direction or any loss in V or F F1. Maximize the smaller absolute reduction in errors, then the sum and the width of the unchanged region. This is model selection, not an unbiased nested estimate.

The [frozen rule](results/vfc-frozen.json) requires both scores at or below 0.025 for F to V or at or above 0.85 for V to F. On disagreement retain the five-class label. No other changes are possible. Score each individual model at these same limits. Two secondary controls disable V to F changes, one also lowers the F to V cutoff to 0.005. Keep all variants fixed across cohorts.

[Development](results/vfc-development.json) errors fell from 489 to 441, with 48 fewer V labeled F and unchanged F labeled V. Excluding 208 from scoring gave 287 to 239. The previous hybrid made 422 errors on development. The new primary rule was chosen for cross-patient agreement, with the two target cohorts reserved for replay.

## Reproduction

Use Python 3.12 with the [sequence study data, caches and models](vf_sequence.md#reproduction-and-checks). Use a separate checkout if the archived reports must remain unchanged. The original training used CPU PyTorch 2.15.0. All five checkpoints stay in the ignored runs directory. Each refit checks scores after reloading the saved weights.

```sh
uv run --locked --group deep python -m scripts.vfc_train full replicate global_only random_only bce_only
uv run --locked python -m scripts.vfc_freeze
uv run --locked --group deep python -m scripts.vfc_evaluate svdb ltdb mitdb edb ltafdb
uv run --locked python -m scripts.vfc_report
uv run --locked --group deep python -m pytest -q tests/test_vfc.py
```

[Replay](../../scripts/vfc_evaluate.py) checks checkpoint and input hashes, verifies the strict split and reproduces all five-class matrices by unit. The [report](../../scripts/vfc_report.py) needs only archived JSON. It reconstructs the comparisons, checking N and S precision, recall and F1 on both matched and full counts. The [routing code](../../src/vfc_policy.py) verifies that every change stays within V and F. Missed references and unmatched detections remain in the full results.

The [offline CSV tool](../../scripts/vft_review.py) accepts a single column in mV. With the optional flag it appends the agreement label and both combined F scores. Scores are uncalibrated and blank for ineligible calls. Choose an unused output path.

```sh
uv run --locked --group deep python -m scripts.vft_review app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/vfc-review.csv --contrastive
```

The 73-row sample preserved the previous six columns. Portable inference on SVDB 855 and the first block of long-term 14184 matched the replay path exactly across 7,675 peak positions, five-class and agreement labels, and both scores at 1,599 eligible positions.
