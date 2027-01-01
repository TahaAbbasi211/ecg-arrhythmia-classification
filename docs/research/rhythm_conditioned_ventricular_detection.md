# Rhythm-conditioned ventricular detection with narrow QRS complexes

The revised research rule corrected **123 of 337** known V-to-S errors
across the three design recordings. The first 48-patient comparison
influenced selection of the strict rule. Its failure in a separate
36-patient cohort led to two additional checks on narrow complexes.
The revised rule changed no predictions on the final 24 patients.
All 28 V-to-S errors remained. Independent benefit is unproven.

| Development patient | Previous V called S | Initial corrections | Strict corrections | Revised corrections | Remaining |
| --- | ---: | ---: | ---: | ---: | ---: |
| p08868 | 210 | 90 | 78 | 69 | 141 |
| p08600 | 67 | 21 | 20 | 20 | 47 |
| p00267 | 60 | 36 | 34 | 34 | 26 |
| Total | 337 | 147 | 132 | 123 | 214 |

All three patients informed design and calibration. They were part
of the preceding study's confirmation sample. All corrections in
this table matched V at both ±100 and ±150 ms.

## Population and comparator

* Start with the [preceding strict rule](cross_patient_waveform_transfer.md)
  on native single-lead Icentia detections. Preserve peak times and
  examine only residual S calls. The previous unscored change in
  p00267 is present in both comparators.
* Learn the projection from 8,086 beats across 309 separate donor
  patients (3,958 N, 1,892 S and 2,236 V). The
  [loader](../../scripts/nqr_donors.py) reuses the established donor
  subset, checks both reference tolerances and requires valid
  waveform windows and enough regular local beats.
* All 174 previously scored native patients are development data.
  They contributed 3,616 residual S calls. Their labels determine
  the decision limits. No donor patient appears in these records
  or any evaluation sample.
* [Commit 0bd56d9](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/0bd56d9)
  froze the scores, decision limits, stricter alternative and
  [48-patient reservation](../../configs/nqr.json) before comparison.
  These were previously screened, unscored s00 recordings. Selection
  used 24 mixed cases ranked by the smaller of S and V counts, 16
  additional recordings ranked by short-long V burden, and eight
  V-free S controls. This enrichment limits prevalence estimates.

## Detection and representation

The [extractor](../../src/nqr_features.py) measures direct preceding
and following RR intervals, including short couplings that the
previous 130-sample bypass could skip. Reject intervals outside
0.22–2 s, boundary windows, flat waveforms and excessive noise.
For each query, use up to 80 nearby regular N proposals as a local
reference. Exclude every query from these anchors and from the
N and V proposal sets. Compare the QRS, its slope and the signal
on either side of the complex with the local median. Subtract that
median, orient by its polarity and average the residual into 24 bins.

The width proxy spans 5% to 95% of squared derivative energy in a
short QRS window. It is an engineering measurement, without manual
onset or offset labels. The narrow route uses a proxy below 80 ms.
It requires a premature beat with a compensatory pause, stable
flanks, a near-normal shape and at least 18 other beats with similar
timing and waveform. The initial and strict versions do not require local V
support here. The short-cycle
and distinct-shape routes use timing-matched upstream V evidence and
reject strong conflicting N matches. The latter two can handle
wider or less regular complexes such as those in p08600 and p00267.

The [projection](../../src/nqr_model.py) robustly scales 45 inputs
and adds interactions between morphology and two rhythm measures,
pause versus coupling and total cycle shortening. It learns separate
V-to-N and V-to-S contrasts. Within each reference class, each
patient contributes equal weight. The fit penalizes dispersion of
individual patient means around their own class mean. This reduces
the incentive to encode patient identity. It cannot establish
patient invariance by itself.

[Five-fold donor evaluation](results/nqr-stress.json) uses held-out
patients in each fold. Spread is the mean within-class standard
deviation of patient score averages divided by the gap between the
two class averages. Lower values indicate less patient variation
relative to separation. The table gives unweighted fold means.

| Model | V/N ROC AUC | V/S ROC AUC | V/N spread | V/S spread |
| --- | ---: | ---: | ---: | ---: |
| Full | 0.973 | 0.948 | 0.224 | 0.301 |
| Without rhythm interactions | 0.973 | 0.953 | 0.223 | 0.297 |
| Without patient penalty | 0.975 | 0.953 | 0.227 | 0.301 |

The patient penalty slightly reduced spread relative to the
unpenalized model. Neither addition increased donor AUC. At the
fixed initial limits on native development data, removing rhythm
interactions recovered 152 V and incorrectly relabeled one N.
Removing the patient penalty recovered 150 V. The full model
recovered 152 V without another change.

## Calibration and sensitivity

The [decision rules](../../src/nqr.py) combine the two projections
with independent waveform, timing and recurrence checks. The
[initial limits](results/nqr-frozen.json) use a route floor or the
largest eligible negative score rounded upward to 0.001 plus 0.015,
whichever is greater. Any call without V at both tolerances counts
as negative, including unscored calls. The strict arm adds 0.025
to each limit. These discriminants have no probability interpretation.

| Route | Eligible | Patients | Controls | Control patients | Initial limit | Strict limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Narrow | 144 | 1 | 9 | 1 | −0.012 | 0.013 |
| Short cycle | 33 | 10 | 4 | 4 | 0.050 | 0.075 |
| Distinct | 55 | 3 | 2 | 2 | 0.173 | 0.198 |

Routes can overlap. [Removing one patient's controls at a time](results/nqr-influence.json)
with the design held fixed left no eligible negative for the narrow
route when p08868 was excluded. Abstaining in that case lost its
78 corrections. The other 59 strict corrections remained and one
additional V was recovered. This diagnostic shares the route design.

Increasing both flank correlations by 0.003 in development changed
one N and two unscored calls with the initial limits. The strict arm
avoided these changes. Increasing the normalized pause by 0.015
changed one S to V even with strict limits. These are perturbations
of derived features and give no guarantee against signal shifts.

## Paired evaluation

| Metric at ±100 ms | Development previous | Development strict | First 48 previous | First 48 strict |
| --- | ---: | ---: | ---: | ---: |
| V called S | 493 | 356 | 240 | 229 |
| S precision | 42.24% | 44.42% | 42.20% | 42.82% |
| Correct S | 1,181/1,875 | 1,181/1,875 | 319/388 | 319/388 |
| Correct N | 730,076/737,944 | 730,076/737,944 | 192,156/193,328 | 192,156/193,328 |
| V recall | 89.51% | 90.36% | 88.08% | 88.31% |
| Correct V | 14,522 | 14,659 | 4,176 | 4,187 |
| Patients with a correct V | 153 | 153 | 39 | 39 |

The 137 strict development corrections included five outside the
targets across four other patients. On 48 independent patients,
30 of 955 residual S calls were eligible. The initial limits
recovered 14 V but changed two N to V and one correct S to V in
p00965. The strict alternative avoided all three changes and
recovered four V in p00965, six in p08638 and one in p07685.
Ten of these 11 used the narrow route. Both paired patient bootstrap
intervals for S precision and V recall gains included zero.

## Failure on the separate confirmation cohort

[Commit 179a7bc](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/179a7bc)
recorded the strict selection and [36 additional patients](../../configs/nqr-replication.json)
before scoring. The sample comprised 16 mixed cases, 16 additional
recordings ranked by short-long V burden and four V-free S controls.
The patient IDs and waveform hashes were separated from the initial
native comparisons. The decision limits remained fixed.

Of 879 S calls, 18 passed eligibility. The strict arm recovered
**zero of 299** V-to-S errors. All 12 changes were false, turning
correct S beats into V in p04795 at both tolerances. S precision fell
from 16.47% to 15.00% and S recall from 114/177 to 102/177 at ±100 ms.
N and V recall were unchanged. The earlier improvement did not
replicate. Patient p01103 had 233 of the 299 missed opportunities.

## Additional evidence for narrow complexes

No changed beat in p04795 had a timing-matched upstream V proposal.
The median width ratio to normal was 0.90. [The revised rule](../../src/nqr_guard.py)
keeps the previous label for a narrow candidate unless its width
proxy exceeds 1.10 times the local normal median **and** its long
waveform correlation with another timing-matched V proposal exceeds
0.85. The query itself and all other queries are excluded from that
reference pool. These proposals come from the upstream classifier and can be wrong.
The other two routes retain their strict limits.

Retrospectively this withdrew the 12 incorrect changes in p04795
and nine confirmed V recoveries in p08868. It kept the 11 correct
changes in the first 48 patients. Of 128 development corrections
across seven patients, 123 came from the targets. These observations
were available during revision and cannot validate the new conditions.

[Commit f411af3](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/f411af3)
froze both checks and [24 additional patient IDs](../../configs/nqr-guard.json)
before scoring. The sample contains 12 mixed cases, eight additional
ventricular cases and four S controls. It excludes all preceding
native cohorts and donor patients.

## Final independent comparison

| Cohort at ±100 ms | Previous V called S | Revised V called S | Patients helped | Revised S precision | Revised V recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development (174) | 493 | 365 | 7 | 44.27% | 90.30% |
| First comparison (48) | 240 | 229 | 3 | 42.82% | 88.31% |
| Failed strict confirmation (36) | 299 | 299 | 0 | 16.47% | 79.91% |
| Final independent sample (24) | 28 | 28 | 0 | 50.75% | 88.67% |

Only the last row evaluates the revised rule on unseen patients.
Twenty patients had residual S calls. Of 250 such calls, one met
the eligibility criteria. Its short-cycle score of −0.322 in p06403
fell below 0.075. No decision reached the added narrow checks.
The 28 missed V beats came from p07389 (21), p06403 (6) and
p00276 (1). The principal limitation was candidate selection.

At ±100 ms the correct counts remained 87,762/89,125 N, 102/145 S
and 2,105/2,374 V. The predictions were identical at both tolerances.
Zero paired differences here give no evidence of improved recovery
or safety when the model actually changes a prediction. Keep this
rule offline. A further study should measure candidate recall by
patient before tuning the decision limits and reserve another
independent sample for confirmation.

## Audit and reproduction

[Initial matrices](results/nqr-results.json), the
[initial patient table](results/nqr-patients.csv) and
[initial events](results/nqr-events.csv) retain the failed comparison.
The [strict summary](results/nqr-strict.json),
[patient table](results/nqr-strict-patients.csv) and
[event ledger](results/nqr-strict-events.csv) use the stricter rule for
all three groups. The [replication matrices](results/nqr-replication.json),
[replication patient table](results/nqr-replication-patients.csv) and
[replication events](results/nqr-replication-events.csv) cover the
separate confirmation. In the replication and strict summaries,
`adaptive` denotes the selected strict rule.

The [final comparison](results/nqr-guard.json) includes full
matrices, a [patient table](results/nqr-guard-patients.csv) and an
[event ledger](results/nqr-guard-events.csv). The
[revised summary](results/nqr-guard-summary.json),
[all patient outcomes](results/nqr-guard-all-patients.csv),
[retained events and V opportunities](results/nqr-guard-all-events.csv)
and [withheld changes](results/nqr-guard-all-withheld.csv) separate
the four stages. The final generator rebuilds the upstream calls
from the physical signal and verifies the revised matrices by
rematching both tolerances. [Additional waveform replay](results/nqr-guard-replay.json)
checks the three targets and the failed p04795 case.

Missed and unresolved beats remain in recall denominators. Q and
unmatched calls outside annotation coverage are unscored.
[Raw replay](results/nqr-replay.json) checks every peak and previous
label on the design cases and changed recordings, then verifies
the timestamps of S-to-V changes. Icentia provided no F references
for this comparison. F preservation is unverified. This offline
study uses future samples. Production and mobile assets are unchanged.

Rebuild the [preceding stage](cross_patient_waveform_transfer.md) and
its caches first. Use the same physical lead, patient identifier and
native peak timeline. The offline review command takes no annotations
and reports the previous, strict and revised decisions side by side.

```sh
uv run --locked --group deep python -m scripts.nqr_data
uv run --locked python -m scripts.nqr_cache
uv run --locked python -m scripts.nqr_donors
uv run --locked python -m scripts.nqr_train
uv run --locked python -m scripts.nqr_stress
uv run --locked python -m scripts.nqr_held
uv run --locked python -m scripts.nqr_report
uv run --locked python -m scripts.nqr_influence
uv run --locked --group deep python -m scripts.nqr_replication
uv run --locked python -m scripts.nqr_strict
uv run --locked --group deep python -m scripts.nqr_replay --development
uv run --locked --group deep python -m scripts.nqr_replay
uv run --locked --group deep python -m scripts.nqr_guard
uv run --locked --group deep python -m scripts.nqr_guard_replay
uv run --locked python -m scripts.nqr_guard_report
uv run --locked python -m pytest -q tests/test_nqr.py
uv run --locked --group deep python -m scripts.nqr_guard_review lead.csv --lead ECG --fs 250 --patient icentia-p08868 --output evidence.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
