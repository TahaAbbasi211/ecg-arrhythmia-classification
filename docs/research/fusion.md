# Fusion review using QRS morphology and hard negatives

**Decision — retain the deployed classifier.** The extra S correction rule corrected 1,036 more N beats across five retrospective cohorts without losing true S or reducing any measured N or V metric. The F review model had a substantial regression on long-term ECG. Its flags should remain separate from automatic labels.

![Fusion review F1 and change in S precision](results/fusion-comparison.png)

## Development

Of the 627 matched fusion beats in development, 370 came from MIT-BIH 208. Twenty-four of 54 subjects had at least one matched F. The full denominator includes seven additional F references missed by the detector. The following [development results](results/fusion-development.json) are for model selection.

| F review method | Full F1 | Full F1 excluding 208 | Average precision on detections |
|---|---:|---:|---:|
| Five-class argmax | 14.59% | 20.30% | — |
| Thresholded five-class F score | 18.33% | 18.31% | 0.0831 |
| Timing and verifier features | 25.26% | 18.41% | 0.1201 |
| Added QRS features | 44.05% | 30.02% | 0.3622 |
| QRS with hard negatives | 32.81% | 32.35% | 0.2628 |
| Geometric mean of both QRS models | 38.91% | 34.61% | 0.3045 |

Hard negatives improved F1 when 208 was excluded from scoring and reduced pooled F1. The geometric mean had the highest minimum. Commit `a06ee23` froze it at an F flag threshold of about 0.46948 before replay. The score is uncalibrated. Additional S corrections require a score at most 0.001. No model or threshold was reselected after replay.

## Retrospective F results

The comparator is the previous five-class model selecting F as the largest score. The deployed N/S/V classifier has no F output. The [paired analysis](results/fusion-summary.json) uses 2,000 draws of entire patients or records with replacement, excluding draws without F support from the F1 difference.

| Cohort | F references | Correct / scored flags | Precision | Recall | Previous F1 | Combined F1 |
|---|---:|---:|---:|---:|---:|---:|
| [Strict DS2](results/fusion-mitdb.json) | 387 | 117 / 154 | 75.97% | 30.23% | 39.86% | 43.25% |
| [SVDB](results/fusion-svdb.json) | 23 | 2 / 53 | 3.77% | 8.70% | 3.45% | 5.26% |
| [European ST-T](results/fusion-edb.json) | 354 | 54 / 694 | 7.78% | 15.25% | 4.78% | 10.31% |
| [Long-term ECG](results/fusion-ltdb.json) | 2,908 | 307 / 2,250 | 13.64% | 10.56% | 38.62% | 11.90% |
| [Long Term AF](results/fusion-ltafdb.json) | 0 | 0 / 40 | 0% | — | — | — |

The 95% intervals for the F1 gains in DS2, SVDB and European ST-T all include zero. On DS2, subject 213 contributed 362 of 387 F references and 111 of the 117 true flags. QRS alone reached 49.43% F1 there. On European ST-T, 623 of the combined flags came from true N. The long-term F1 difference was −26.71 percentage points with a 95% interval of −35.96 to −0.97. Only seven records contribute to this estimate. There were 1,714 true V among the long-term flags, including 1,381 in 14184. Changing these labels automatically would be especially risky. On the negative control the false flag count fell from 427 to 40 in 72 hours.

## Additional S corrections

| Cohort | Previous S precision | New S precision | Extra N corrected | Units changed |
|---|---:|---:|---:|---:|
| Strict DS2 | 34.809% | 34.862% | 1 | 1/21 |
| SVDB | 51.886% | 52.391% | 82 | 3/78 |
| European ST-T | 5.797% | 5.811% | 19 | 5/79 |
| Long-term ECG | 2.030% | 2.058% | 589 | 2/7 |
| Long Term AF | 48.635% | 49.898% | 345 | 5/12 |

All 1,036 additional changes were matched N beats. The earlier guard's four unmatched transfers in long-term ECG remain. The comparison passed in each cohort for full and matched counts, with no individual losses where metrics were defined in both versions. The paired 95% intervals for S precision gains include zero in DS2, SVDB and long-term ECG. In long-term ECG 588 of 589 corrections came from 14149. No new patients were reserved for this experiment.

Relaxing the multiclass limit alone lost one true S each in SVDB and European ST-T and moved two real V already mislabeled S into N in long-term ECG. The low fusion score requirement blocked those four changes. This evidence supports further testing of the low-score rule, even though high scores gave unreliable F flags. The two endpoints are distinct.

## Protocol

This retrospective experiment adds a review flag for fusion beats. A positive flag never overwrites an N, S or V prediction. Separately, a very low fusion score can allow additional S to N corrections beyond the [previous multiclass screen](vf_guard.md). The reference for the latter experiment is the frozen cautious rule. Keep the deployed model unchanged.

Use all 54 development patients in the same four [patient folds](results/fusion-training.json). A binary histogram gradient boosting model uses 90 iterations, 12 leaves, minimum leaf size 30, learning rate 0.09, L2 penalty 2 and seed 42. The evidence control uses the previous verifier's 54 features. The QRS and mined models add 60 features. Use every matched F and draw 3,000 more F in each fit with per-beat probability proportional to the inverse square root of that patient's F count. Draw up to 15,000 N, 1,500 S, 6,000 V and 2,000 unmatched events without replacement. Exclude Q. Validation retains the original event counts.

The [extractor](../../src/fusion.py) centers a 72-sample window around each detection at 360 Hz. It normalizes amplitude and orients waveforms to a median template. An alternative template uses the most dissimilar quartile of early beats with a fallback to all beats for sparse segments. Projection toward that template, residual error, slope, derivative energy distribution, ranks and neighboring morphology describe each beat. These are signal descriptors. Neither template is a labeled ventricular reference. The procedure uses future samples and resets for every recording or long-term block.

In each outer split, the [training script](../../scripts/fusion_train.py) trains pilot QRS models on two of the remaining three folds and scores the third. The mined fit replaces half of each subsampled negative pool with its most convincing false positives. A pilot fit serves both directions for each unordered pair of excluded folds. Neither pilot nor final training uses the outer test patients. For full-data refitting the four out-of-fold QRS predictions supply mining scores.

## Selection and endpoints

Compare the previous five-class argmax and a threshold on its F score with the evidence control, QRS model, mined model and geometric mean of the last two. Choose each threshold to maximize the lower of two full F1 scores, one pooled and one omitting the most F-rich subject from scoring. Ties favor the higher threshold. Choose the specialist with the best such minimum. The omission is a sensitivity analysis of the predictions. It leaves the fold fits untouched. This search uses development labels, making the selection estimates optimistic.

F evaluation uses classified detections before peak confirmation, one-to-one reference matching within 100 ms and missed F references as false negatives. Unmatched flagged events count as false positives. Q is ignored. Average precision covers scored detections only. Thresholds for the [selected model and comparators](results/fusion-frozen.json) stay fixed for all cohorts. Strict DS2 and European ST-T use patient groups. SVDB, long-term ECG and Long Term AF use records. Long Term AF is a negative control without F references. All cohorts have been examined in earlier studies.

The S experiment uses the original N/S agreement proposals after peak confirmation and preserves every prior cautious correction. Test relaxing the five-class V + F + X score ceiling from 0.001 to 0.005 with the N floor fixed at 0.99. Additional changes require a specialist score at or below the smaller of 0.001 and one tenth of the F flag threshold. A separate control omits this extra check. Require higher S precision with unchanged or better N and V precision, recall and F1 plus S recall and F1, on full and matched counts. Check individual units for losses as well.

## Reproduction and checks

Use Python 3.12 from the repository root with the [multiclass study](vf_guard.md#reproduction) data, local models and previous replay caches present. Run the following in a separate checkout if the archived reports must remain untouched. Numeric exports stay in the ignored runs directory. Recreate the Long Term AF blocks before replay. They require about 483 MB of local storage.

```sh
uv run --locked python -m scripts.fusion_train
uv run --locked python -m scripts.fusion_freeze
uv run --locked python -m scripts.fusion_af
uv run --locked python -m scripts.fusion_replay mitdb
uv run --locked python -m scripts.fusion_replay svdb
uv run --locked python -m scripts.fusion_replay edb
uv run --locked python -m scripts.fusion_replay ltdb
uv run --locked python -m scripts.fusion_replay ltafdb
uv run --locked python -m scripts.fusion_report
```

[Replay](../../scripts/fusion_replay.py) checks historical production and confirmed counts, aligns the earlier retained S features and references, and verifies changes against the archived cautious policy by unit. Each model export agreed with scikit-learn over 237,235 examples within 2.23 × 10⁻¹⁶. A numerical test exposed an unstable rank when two beats were equidistant from their midpoint template. Enforcing the mathematical tie after freezing left all training features identical and changed six EDB feature rows without changing any specialist scores. No operating point changed.

The [CSV review tool](../../scripts/fusion_review.py) accepts a single column in mV and preserves production labels alongside the previous guard, experimental corrections and F flags. A row marked removed by the earlier peak filter can still carry a review score because F evaluation precedes that filter. Use a new output path.

```sh
uv run --locked python -m scripts.fusion_review app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/fusion-review.csv
```

The sample returned 73 events and zero flags. On MIT-BIH 213 and SVDB 867, all 6,245 portable peak positions, labels and flags matched the cached path. Fusion scores agreed within 1e-12. The two records produced 131 flags and 57 additional S to N changes.
