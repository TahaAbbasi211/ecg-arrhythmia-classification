# Polarity-invariant morphology and cross-patient prototypes

The primary research policy corrected **32 of 63** V-to-S errors on
the two design patients. The first independent comparison produced
one correct S-to-V change in p10473. Both design patients contributed
to threshold selection. They cannot establish generalization.

| Design patient | Previous V called S | Corrected | Remaining | Corrected with extra 0.08 margin |
| --- | ---: | ---: | ---: | ---: |
| p02307 | 56 | 25 | 31 | 23 |
| p06695 | 7 | 7 | 0 | 7 |
| Total | 63 | 32 | 31 | 30 |

All 32 changes matched V at ±100 and ±150 ms. In p02307 seven came
from the discordant group and 18 from the recurrent group. All seven
in p06695 came from the amplified group.

## Model and comparator

The [reconstructed comparator](../../scripts/pic_cache.py) includes
the [six previous morphology routes](continuous_morphology_retrieval.md),
including the supplementary decisions. The new stage evaluates only
remaining S calls and can retain S or change to V. It preserves all
other predictions and all peak times. The development audit checks
the prior patient table, matches each call to the original references
and rematches any altered timeline at both tolerances. Missed and
unresolved beats stay in recall denominators. Q and unmatched calls
outside annotation coverage are unscored.

The [metric](../../src/pic_model.py) uses 8,086 confirmed beats from
309 separate donors. These include 3,958 N, 1,892 S and 2,236 V.
The model takes the magnitudes of morphology residuals and shape
correlations while retaining timing, width, relative energy and
amplitude. It learns V/N and V/S projections with equal patient
weight within each reference class and a penalty on within-class
variation between patients. The embedding combines those projections
with robustly scaled, clipped waveform and rhythm features.

For each class, each donor supplies a single median prototype. The
five nearest distinct donors per class contribute Euclidean distances.
The retrieval advantage is the smaller mean N or S distance minus
the mean V distance. The [verifier](../../src/pic.py) combines this
advantage with the learned projections and subtracts a penalty for
dispersion among the five V distances. It also checks rhythm, local
prototype similarity, signal quality and the surrounding waveforms.
The metric ignores polarity in the selected coordinates. The test
suite also checks lead reversal on a synthetic fixed timeline.
Neither test establishes invariance of the entire upstream peak
detector or the downstream labels on arbitrary signals.

[Five-fold donor evaluation](results/pic-diagnostics.json) refits the
metric and all prototypes without the patients in each test fold.
Unweighted mean ROC AUC values were as follows.

| Contrast | Projection | Prototype distance difference |
| --- | ---: | ---: |
| V versus N | 0.973 | 0.973 |
| V versus S | 0.952 | 0.962 |

These scores measure donor discrimination. They cannot predict the
number of automatic corrections in the more selective native sample.

## Group-conditional risk calibration

[Commit 5b8e764](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/5b8e764)
froze the [prototype bank and limits](results/pic-frozen.json) and
[40 patient IDs](../../configs/pic.json) before scoring the first
comparison. Groups are assigned in table order. Recurrence counts
other beats with similar timing and waveform in the same recording.

| Group | Definition | Control beats | Control patients | Limit |
| --- | --- | ---: | ---: | ---: |
| Amplified | Amplitude ratio above 1.45 | 96 | 49 | 1.35 |
| Discordant | Absolute local QRS correlation below 0.65 and fewer than 20 repeats | 159 | 75 | 0.90 |
| Recurrent | At least 20 repeats | 2,115 | 153 | 0.61 |
| Other | Remaining eligible beats | 2,575 | 351 | 0.88 |

Eligibility requires valid features, a local ventricular proposal,
a coupling ratio between 0.36 and 0.96, following interval ratio
above 0.85 and noise ratio below 0.045. The [calibrator](../../scripts/pic_train.py)
treats every eligible case without confirmed V at both tolerances
as a control. It takes the highest control score per patient, requires
at least 30 control patients per group and uses the largest patient
maximum rounded up to 0.01 plus 0.02. The strict arm requires an
additional margin above 0.08. This empirical choice controls observed
development errors only. It supplies no prospective risk guarantee.

Thresholds can depend on one patient. The top amplified control came
from p06695 at 1.327 versus −0.678 for the next patient's maximum.
The highest recurrent control came from p02307. Leaving each patient's
controls out in turn while holding the feature design fixed recovered
39 V but changed one correct S in p10417, four N already called S
and three unscored Q to V. The strict arm retained 37 recoveries but
still lost the S and changed three N and three Q. The full model
therefore remains a research experiment.

## Independent comparisons

The first 40 native s00 records comprised 18 mixed cases, 16 additional
records ranked by short-long ventricular burden and six V-free S
controls. After inspecting this sample, [commit d51ddde](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/d51ddde)
reserved [20 more patients](../../configs/pic-replication.json) with
two mixed cases, 14 additional ventricular records and four controls.
The metric, banks and limits stayed frozen. Patient identifiers and
waveform hashes were checked across all native groups. Donor patients
were excluded. Prior screening used aggregate class counts, so the
samples do not estimate population prevalence.

| Metric at ±100 ms | Development | First comparison | Replication |
| --- | ---: | ---: | ---: |
| Patients | 474 | 40 | 20 |
| Remaining S predictions | 7,525 | 864 | 82 |
| Eligible calls | 5,800 | 671 | 37 |
| V called S, previous → new | 1,007 → 970 | 19 → 18 | 0 → 0 |
| Patients with V-to-S errors | 78 | 6 | 0 |
| Corrected beats | 37 | 1 | 0 |
| Patients helped | 5 | 1 | 0 |
| Correct N | 1,868,664 | 177,152 | 58,447 |
| Correct S | 2,119 | 101 | 34 |
| S precision | 36.89% → 37.13% | 13.67% → 13.69% | 65.38% unchanged |
| V recall | 87.79% → 87.88% | 93.39% → 93.47% | 94.82% unchanged |

The first sample's only change was a true V in p10473 at peak
535718 on the 360 Hz timeline. It passed both margins and matched V
at both tolerances. The number of patients with at least one correct
V stayed at 34. Seven errors remained in p10356, five in p00264,
three in p10473 and one each in p10928, p08955 and p00992.

The replication sample had 984 reference V beats but zero residual
V-to-S errors. It checks for false changes only. Across both samples,
one of 19 errors was recovered. Patient-paired bootstrap 95% intervals
for improvement included zero for both V recall (0 to 0.150 percentage
points) and S precision (0 to 0.339 percentage points). The observed
benefit depends on a single patient. There was no observed loss of
N, S or V precision or recall in either frozen comparison at either
tolerance. No F reference beats were available. Production and mobile
assets remain unchanged.

### Contribution of retrieval

[Component comparisons](results/pic-comparison.json) recalibrated each
alternative on development data only. Local evidence alone and local
evidence with the two learned projections each recovered 36 V in four
development patients. Neither changed any independent prediction.
Adding cross-patient prototype distances recovered 37 V in five
development patients and the one V in p10473. Of 37 development
recoveries, only five were outside the two targets. The strict arm
recovered 34 in development and the same one in the first comparison.
A larger sample with confirmed residual V-to-S errors is needed before
assessing patient-level reliability.

## Reproduction and audit

[Initial results](results/pic-results.json), the
[residual ledger](results/pic-events.csv) and [patient table](results/pic-patients.csv)
cover development and the first comparison. The [replication](results/pic-replication.json)
gives separate and combined estimates, with its own
[ledger](results/pic-replication-events.csv) and
[patient table](results/pic-replication-patients.csv).
Reference counts use N, S, V, F, Q and unmatched order.
[Raw waveform replay](results/pic-replay.json) checks changed patients
and the first sample's error cases. [Replication replay](results/pic-confirmation-replay.json)
also checks the closest eligible abstention in each represented group.
The offline review command uses the physical signal and identifier
without annotation inputs. It uses future beats.

Rebuild the [previous CMR experiment](continuous_morphology_retrieval.md)
and [NQR donor cache](rhythm_conditioned_ventricular_detection.md) first.

```sh
uv run --locked --group deep python -m scripts.pic_data
uv run --locked python -m scripts.pic_train
uv run --locked python -m scripts.pic_report
uv run --locked python -m scripts.pic_diagnostics
uv run --locked --group deep python -m scripts.pic_replay
uv run --locked --group deep python -m scripts.pic_reserve
uv run --locked python -m scripts.pic_replication
uv run --locked python -m scripts.pic_comparison
uv run --locked --group deep python -m scripts.pic_confirmation_replay
uv run --locked python -m pytest -q tests/test_pic.py
uv run --locked --group deep python -m scripts.pic_review lead.csv --lead ECG --fs 250 --patient icentia-p02307 --output evidence.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
