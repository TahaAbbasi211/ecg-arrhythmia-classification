# Mixture of experts for V and F

**Keep this model in research.** The primary mixture preserved or reduced pair errors relative to contrastive agreement in all four cohorts. It still trailed the Transformer on strict DS2 and European ST-T. The simple rate-only rule had fewer errors on both. All original five-class N and S calls and their precision, recall and F1 were unchanged, including within units. Production has no F output.

![Both experts and the frozen mixture by cohort](results/vfm-comparison.png)

## Results

Commit `082ca06` froze the rule before replay. [Paired comparisons](results/vfm-summary.json) use 2,000 draws over patients on strict DS2 and European ST-T, records elsewhere. The interval is for mixture minus contrastive error counts. The two directional columns show the new model only.

| Cohort | Transformer | Contrastive | Mixture | Change (95% interval) | V as F | F as V | V F1 | F F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Strict DS2](results/vfm-mitdb.json) | 66 | 82 | 70 | −12 [−34, 0] | 35 | 35 | 95.74% | 45.25% |
| [European ST-T](results/vfm-edb.json) | 156 | 193 | 169 | −24 [−71, +1] | 10 | 159 | 69.31% | 10.10% |
| [SVDB](results/vfm-svdb.json) | 53 | 28 | 28 | 0 [0, 0] | 25 | 3 | 83.01% | 3.67% |
| [Long-term ECG](results/vfm-ltdb.json) | 2,236 | 1,638 | 1,633 | −5 [−24, +12] | 1,385 | 248 | 90.64% | 38.63% |
| [Long Term AF](results/vfm-ltafdb.json) | 45 | 51 | 51 | 0 [0, 0] | 51 | — | 62.99% | No F references |

Relative to contrastive agreement, two of 21 DS2 patients improved and none worsened. Three of 79 European ST-T patients improved and one worsened. The intervals include zero. Patient identity across databases is unverified. These data have been used in prior analyses.

On long-term ECG the guard prevented 12 V misclassifications but lost seven true F, lowering F recall from 40.06% to 39.82% and F1 from 38.72% to 38.63%. Two of seven records improved and one worsened. SVDB had only two correct F predictions in 23 references. The AF control had 425 total false F labels, unchanged from contrastive agreement.

### Controls and uncertainty

| Errors | No guard | Median only | No floor or guard | Rate only | Consensus | Average |
|---|---:|---:|---:|---:|---:|---:|
| Strict DS2 | 70 | 77 | 66 | 66 | 82 | 81 |
| European ST-T | 169 | 174 | 145 | 156 | 192 | 182 |
| SVDB | 47 | 37 | 58 | 28 | 32 | 33 |
| Long-term ECG | 2,516 | 1,777 | 2,852 | 1,638 | 1,689 | 1,549 |
| Long Term AF | 45 | 40 | 49 | 51 | 51 | 45 |

The upper quartile improved on the unguarded median on strict DS2 and European ST-T and worsened both 128 Hz target cohorts. The deterministic guard accounts for protecting the low-rate results. On strict DS2, when the interquartile range crossed the decision cutoff the mixture made 20 errors in 46 matched V/F disagreements, compared with 6 in 15 elsewhere. On European ST-T those counts were 30 in 55 and 8 in 18. The separation is weak. These scores should not be used as confidence guarantees.

The no-floor control indicates that the parent floor may prevent useful F corrections. It also introduces many errors on low-rate signals. Investigate this in a separate patient-separated analysis without selecting a new primary rule from these tables.

## Protocol

Combine the [Transformer](vf_sequence.md) and [contrastive models](vf_contrast.md) without changing the deployed classifier. The primary endpoint is the sum of V labeled F and F labeled V. Seek at most 28 errors on SVDB and 1,638 on long-term ECG, and fewer than 82 on strict DS2 and 193 on European ST-T. Also compare with the better previous expert on each cohort, including 66 and 156 errors from the Transformer on the last two. Inspect both directions, V and F precision, recall and F1, and all false F labels in the 72-hour AF negative control. Keep every five-class N, S and X decision unchanged. These are retrospective cohorts. Previous results informed the study and the sampling-rate guard. None supplies training labels to the gate.

## Gate development

Use the [same four patient folds](../../scripts/vfm_train.py) as both expert studies. The previous five-class label must be V or F. The original experts disagree on 79 development calls, including only 63 V/F pairs from ten patients. A first router reverting to the parent if its quartiles straddled 0.5 produced 420 pair errors but increased F labeled V to 291 compared with 283 for the Transformer. Expand Transformer V-to-F proposals by lowering the combined F threshold from 0.80 to 0.50. Keep its reverse threshold at 0.20 and retain the original two-seed contrastive rule. This yields 110 disagreements. Train on the 88 matched V/F pairs from 13 patients, ignoring other reference classes for fitting.

The [sparse gate](../../src/vf_moe.py) learns when the Transformer proposal is correct. Its six features are the proposed class sign, signed support for that class from the parent and both experts, and two absolute differences between seed scores. Scores incorporate the parent log odds. Fit 256 L2-regularized logistic regressions. For each draw assign an independent exponential weight to each patient, divide by the square root of that patient's number of eligible pairs, and normalize to mean one over beats. Convert Transformer win scores to F support by complementing them when it proposes V. Quartiles describe sensitivity to patient weighting, without accounting for refitting the experts. They are uncalibrated.

Accept agreements. On disagreements choose the expert proposing F if the upper quartile of support reaches 0.45. When adding F to a parent V, also require an original five-class F score of at least 0.10. Otherwise choose V. [Development selection](results/vfm-development.json) explored lower quartiles, medians and upper quartiles, different cutoffs and parent floors. The selected rule favors retaining F while reducing pair errors. It produced 416 errors compared with 422 and 441 for the prior Transformer and contrastive experts. Its V-as-F count was 140 versus 139 for the Transformer. These estimates reuse the gate training pairs and are optimistic.

## Sampling-rate guard and controls

Development rates are 257 and 360 Hz. When converting to 360 Hz more than doubles the native sample count, use the contrastive decision and veto new V-to-F changes unless the original Transformer also supports F at 0.80. This deterministic guard overrides the learned gate on all such blocks. Both target cohorts where the Transformer previously regressed have 128 Hz inputs. The guard is a hypothesis motivated by that history and its benefit cannot be attributed to sampling rate alone. The code receives the native rate and no dataset name or patient identifier.

[Freeze](results/vfm-frozen.json) the gate and controls before replay. Compare routing without the rate guard, using the median instead of the upper quartile without the guard, dropping the parent floor without the guard, choosing the original contrastive expert below 180 Hz and the original Transformer elsewhere, requiring agreement between the expanded proposal and contrastive expert, and averaging all four raw scores before applying original Transformer thresholds. Keep the primary rule fixed across cohorts. Use the same paired bootstrap and full denominators as the [previous study](vf_contrast.md).

## Reproduction

Use the [contrastive study prerequisites](vf_contrast.md#reproduction), previous out-of-fold arrays, checkpoints and replay caches. Use a separate checkout to preserve the original reports. The [report](../../scripts/vfm_report.py) alone needs only the archived JSON and default development environment.

```sh
uv run --locked python -m scripts.vfm_train
uv run --locked --group deep python -m scripts.vfm_evaluate mitdb edb svdb ltdb ltafdb
uv run --locked python -m scripts.vfm_report
uv run --locked python -m pytest -q tests/test_vfm.py
uv run --locked --group deep python -m scripts.vft_review app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/vfm-review.csv --moe
```

[Replay](../../scripts/vfm_evaluate.py) verifies both experts against archived per-unit confusion matrices. The [CSV](../../scripts/vft_review.py) retains all prior columns and adds the decision, route and three F support quartiles. Only disagreements have quartiles, even when the low-rate guard overrides the estimate. Use the native sample rate. The 73-event sample preserved prior values. On MIT-BIH 213 and SVDB 855, portable and cached paths matched exactly on 5,786 peak positions and label sets, 660 eligible routes and 63 sets of quartiles.

## Follow-up

The [patient-separated gate check](vf_gate_validation.md) tests the parent F score floor with separate expert, gate and evaluation patients. Removing the floor increased development errors by 13, all on one patient. The original frozen mixture is unchanged.
