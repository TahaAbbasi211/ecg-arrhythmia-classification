# Domain-adaptive fusion review

**Decision.** Leave the deployed model unchanged. The original two-stage
ensemble lost five correct V calls in two databases. The revised selector
protected all N, S and V metrics in the replays but had no effect in a
separate confirmation on Long-Term ST. It remains an offline experiment.

## Comparison and patient separation

The comparator is the [primary conformal reviewer](conformal_review.md)
on the entire recording. Keep the original annotations, detector, alignment,
rejections, missed references and extra detections. No patient labels are
requested at inference. The new selector can override a deferral, so the
parent's calibration target cannot be transferred to its output.

Use the 54 MIT-BIH DS1 and INCART development groups and 79 European ST-T
groups. The latter previously calibrated the conformal comparator and now
belong to training. Of 133 groups, 121 provided 32,493 usable candidate
detections including 593 F. The previous encoders and rankers retain their
existing development folds and SDDB training history. Keep development
patients together across records. Assign European ST-T patients in stable
archive order modulo four. Exclude Q from fitting and scoring. Store the
[participating patient folds and model hashes](results/ha-frozen.json).

Use disjoint evaluation groups from MIT-BIH strict DS2 (exclude 202 because
201 was used for development), SVDB, Long-Term ECG, Leipzig and Long-Term ST.
Previous research has examined these databases. Patient separation uses
documented identifiers within each database. Cross-database identity cannot
be established from the available identifiers.

## Models and selection

1. Consider original F, V, previous review and high-ranking X detections
   with valid dual leads. Never change N or S. Use local rhythm over ±8
   and ±64 detections, both lead shapes and similarity to N, V and F
   templates from this recording. Exclude a candidate's own template.
2. Fit three pairs of histogram gradient boosting classifiers on different
   views of engineered features and downsampled waveforms. The first head
   scores V or F against other classes. The second scores F within V and F.
   Multiply the two probabilities per expert. Use a weighted bootstrap
   with inverse square root patient frequency and additional sampling
   weight for hard negatives at stage one and F at stage two.
3. Subtract 0.75 times the between-expert standard deviation from the mean.
   Fit a regularized logistic calibrator on out-of-fold predictions. Interact
   the logit with six unlabeled recording features covering median RR, RR
   dispersion, ventricular and F call density, and median residual morphology
   on each lead. Standardize with training statistics and clip at two standard
   deviations. The complete recording supplies the profile, so this is offline.
4. Select rules on development scores using patient coverage first, then
   improvements outside the largest contributor. Require pure F additions
   and no lost F for the veto on the selection sample. Limit interventions to
   three per patient per route. These are selection diagnostics. Each patient's
   base predictions are out of fold, but the stacked calibration and threshold
   search reuse the development pool. Only the external replays assess transfer.

| Development variant | Average precision | Brier score |
|---|---:|---:|
| Full | 0.3422 | 0.01418 |
| Global calibration | 0.3057 | 0.01468 |
| Conditional head alone | 0.2274 | 0.01712 |
| No disagreement penalty | 0.3321 | 0.01417 |

The full variant ranked candidates best. The penalty did not improve Brier
score. The [six fitted tree ensembles](results/ha-models.json) use a portable
JSON representation verified against scikit-learn predictions.

## First replay and revision

Commit `e0ef575` froze the original thresholds before scoring. A broadcasting
fix repeated the same recording profile across candidate rows without changing
the fitted models. We verified identical original event matrices and F scores
against the earlier conformal study on every patient. The original selector
gained one true F on MIT-BIH and seven on Long-Term ECG, but converted four
correct V calls on Long-Term ECG and one on SVDB to F. False F increased
by seven and one respectively. It made no scored changes on Leipzig.

After inspecting errors on these cohorts we added a stronger guard at
`d6db930`. Their revised results below are exploratory. Require five automatic
parent F calls and expert spread at most 0.10 before adding F. For V, require
calibrated score ≥0.20, both rankers ≥0.80, F shape similarity ≥0.985 and
a lead over V of ≥0.15. For deferred or X calls use score ≥0.15, rankers
≥0.90, similarity ≥0.95 and a margin ≥0.05 or score ≥0.80. The prior veto
can still defer an automatic F with strong V similarity. The guard sees only
scores, templates and parent predictions.

| Revised replay | Correct F | F recall | F precision | F→V | V→F |
|---|---:|---:|---:|---:|---:|
| Leipzig F-positive | 23 → 24 / 160 | 14.38% → 15.00% | 52.27% → 53.33% | 62 → 62 | 2 → 2 |
| MIT-BIH strict | 107 → 108 / 387 | 27.65% → 27.91% | 87.70% → 87.80% | 32 → 32 | 13 → 13 |
| SVDB | 0 → 0 / 23 | 0% → 0% | 0% → 0% | 3 → 3 | 8 → 8 |
| Long-Term ECG | 496 → 501 / 2908 | 17.06% → 17.23% | 57.08% → 57.26% | 250 → 248 | 153 → 154 |

The 29 Leipzig control prefixes had no scored F calls before or after.
Across the four replays the guard recovered seven F from four patients,
including two previously classified V. The other five came from review.
One extra V→F error came from review on Long-Term ECG. Consequently
precision rose slightly while the absolute number of false positives
increased by one. No correct V prediction was lost. Long-Term ECG gained
five true F across two patients, with two outside the largest contributor.
The paired patient bootstrap interval for additional true F was 0–11 and
for the decrease in bidirectional V/F errors was −3 to 6 (2,000 draws).
The other gains each came from a single patient.

## Independent confirmation of the revision

Both selectors were fixed before this stage scored the [Long-Term ST archive](multilead.md).
The three arms overlap in patient identity and must stay separate. We applied
the same full-timeline conformal parent to each patient in each arm.

| Arm | Patients | Reference F | Parent TP | Original TP | Guarded TP |
|---|---:|---:|---:|---:|---:|
| First | 80 | 5 | 0 | 0 | 0 |
| Enriched | 32 | 71 | 9 | 9 | 9 |
| Remaining | 19 | 521 | 112 | 114 | 112 |

On the remaining arm only, the original rule recovered two F→V errors from
one patient, improving recall from 21.50% to 21.88% and precision from 59.26%
to 59.69%. The guard made no changes in any arm. We did not switch policies
by database after observing the outcomes. There is no confirmed improvement
for the revised rule. Further work needs independent F-positive patients
and more diverse high-confidence V templates.

## Reproduction

The [complete report](results/ha-summary.json) includes protected-class
precision, recall and F1, paired controls, changes to review load, excluded
annotations and patient bootstrap intervals. Replay from the committed
scores and check the parent hashes without PyTorch or raw ECGs.

```sh
uv run --locked python -m scripts.ha_report
uv run --locked python -m pytest -q tests/test_domain_review.py
```

For regeneration, prepare the [conformal inputs](conformal_review.md#reproduction)
and prior research archives, including development, European ST-T and LTSTDB.
Keep the prior models and caches fixed. Training here used scikit-learn 1.9.1.

```sh
uv run --locked --group deep python -m scripts.ha_cache
uv run --locked --group deep python -m scripts.ha_train
uv run --locked --group deep python -m scripts.ha_freeze
uv run --locked --group deep python -m scripts.ha_study leipzig mitdb svdb ltdb ltstdb
uv run --locked python -m scripts.ha_report --write
```

To run the guarded research variant on one patient's synchronized leads
in mV, provide the original sampling rate and a fresh output filename.

```sh
uv run --locked --group deep python -m scripts.vft_review input.csv --column II --second-column V1 --fs 977 --domain-review --output review.csv
```

Compare `conformal_decision` with `domain_decision`. The latter is the
new output. `refer_F` still describes the parent. The candidate score and
expert spread appear in `domain_F_score` and `expert_F_std`. The x104 replay
reproduced the change at detection index 2159 across 4,261 rows. The x0029
CSV run matched all 404 parent decisions.
