# Cross-patient waveform transfer for ventricular detection

The stricter research rule recovered **67 of 93** reference V beats
previously labeled S in the three requested recordings. All three
patients informed design and calibration. This gain measures performance
on known errors. The first independent comparison exposed a true S
loss with the initial rule.

| Development patient | Previous V called S | Initial corrections | Strict corrections | Strict residual errors |
| --- | ---: | ---: | ---: | ---: |
| p09355 | 57 | 49 | 46 | 11 |
| p00802 | 17 | 16 | 16 | 1 |
| p07991 | 19 | 9 | 5 | 14 |
| Total | 93 | 74 | 67 | 26 |

## Cohorts and scope

The [previous comparison](beat_context_morphology.md) used two
timelines. All three targets were on the native timeline. This study
keeps those detections and only revisits remaining S calls. Earlier
stages of the comparator still use retrieval. The new detector
operates without V prototypes. The sparse recovery pipeline and
deployed assets are unchanged. This offline analysis uses future beats.

* The [donor loader](../../scripts/cpt_donors.py) reused the disjoint
  donor subset from the [morphology archive](results/ibv-bank.json).
  It extracted new waveform measurements for 8,130 usable beats from
  310 patients (3,985 N, 1,902 S, 2,243 V), using labels consistent
  across both matching tolerances.
* Development included all 72 previously scored native patients,
  with 2,010 residual S calls. No development patient was used
  to fit the transfer models.
* The [initial independent cohort](../../configs/cpt-native.json)
  used all 66 remaining patients with later recordings in the
  [prior screening pool](../../configs/ibv-followup.json). They had
  been screened but excluded from earlier scored comparisons.
  Segment selection used reference counts to enrich for short-long
  V sequences. This is a retrospective, enriched Icentia sample.
  [Commit 6d5473a](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/6d5473a)
  froze the transfer weights, limits, strict alternative and patient
  selection before independent scoring.

## Method

The [feature extractor](../../src/cpt_features.py) filters at 1.5–40 Hz,
aligns to the dominant local deflection and normalizes amplitude and
polarity. It measures QRS derivative energy, slope, dispersion,
recovery and neighboring waveform correlations. It compares each
beat directly with its two flanking beats. It skips deflections
within 130 samples at 360 Hz for timing and scales RR by a 31-beat
median. The 42 inputs include a 24-bin waveform profile. No reference
labels, patient identifiers, local class assignments or V templates
enter these features.

[Five patient folds](../../src/cpt_transfer.py) train two regularized
logistic models each. One uses morphology and flank features. The
other adds RR timing. Each fit excludes one fold, centers by training
medians and scales by interquartile range. Each patient contributes
equal total weight within a class. V carries half the weight, N and
S one quarter each. For native decisions use the minimum score across
the five fits for each model type. These weighted scores do not
estimate clinical probabilities.

On the excluded donor folds, mean V-versus-S ROC AUC was 0.941 for
morphology and 0.939 with RR. Mean V-versus-N/S ROC AUC was 0.947
and 0.948. These are unweighted averages of five fold scores on
selected donor beats. They measure a different task from changing
the residual S decisions on native recordings.

The [decision rules](../../src/cpt.py) require a premature beat,
consistent flanks, valid surrounding cycles and bounded relative
amplitude. Three routes score different patterns.

1. Relative broadening with moderate waveform change uses both
   transfer scores, dispersion relative to the flanks, slope
   disagreement and the recovery signal. This can act without
   any locally retrieved V, as in p09355.
2. Inverted QRS shape and slope with opposite recovery polarity
   use morphology evidence, waveform deviation and the next RR.
   Strong differences from both flanks can overcome an earlier
   conflicting N match, as in p00802.
3. Similar QRS shape with a compensatory pause uses joint evidence,
   timing asymmetry and recovery variation. This route faces the
   greatest overlap between S and V in p07991.

| Route | Eligible | Patients | Controls across trials | Control patients | Initial limit | Strict limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Broadened | 66 | 7 | 14 | 8 | −0.100 | −0.075 |
| Inverted | 18 | 1 | 2 | 1 | 0.379 | 0.404 |
| Compensated | 26 | 1 | 12 | 1 | 1.313 | 1.338 |

[Calibration](results/cpt-frozen.json) treats every call without
confirmation of V at both tolerances as a negative, including
unscored calls. It uses the worst eligible negative score across
the minimum and mean model votes and 14 single-feature shifts.
Round that score upward to 0.001, add 0.010 and enforce a design
floor. Changes require strict exceedance. Negative counts can
include cases admitted only during a shift. The inverted route
has only two unscored controls. The last two routes each rely on
one development patient. These limits provide no safety guarantee.

## Development and first independent evaluation

| Metric at ±100 ms | Development previous | Initial | Strict | First 66 previous | Initial | Strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V called S | 135 | 61 | 68 | 33 | 33 | 33 |
| S precision | 46.73% | 49.06% | 48.83% | 39.36% | 39.25% | 39.36% |
| Correct S | 729 | 729 | 729 | 209 | 208 | 209 |
| Correct N | 289,227 | 289,227 | 289,227 | 284,539 | 284,539 | 284,539 |
| V recall | 91.43% | 92.11% | 92.04% | 85.69% | 85.69% | 85.69% |
| Patients with a correct V | 59 | 59 | 59 | 62 | 62 | 62 |

The initial rule recovered 74 development V beats, compared with
71 when both transfer scores were set to 0.5 and 75 with mean votes.
All gains came from the three targets. On the first 66 patients,
11 of 698 S calls were eligible. The initial, neutral and mean rules
all changed one correct S to V in p02131, sample 372,215. The initial
score was −0.0873. The strict arm preserved that S and made no changes
on any of these patients at either tolerance. Of the 33 V-to-S errors,
30 failed eligibility, including all 16 in p01357. The first cohort
therefore influenced selection of the strict arm.

## Separate confirmation

[Commit c8d7dec](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/c8d7dec)
recorded the strict selection and [36 additional patients](../../configs/cpt-replication.json)
before scoring them. These s00 recordings were screened out of earlier
sparse studies. The cohort included 16 mixed cases ranked by the
smaller of the S and V counts, 16 more selected by short-long V burden
and four V-free S controls. Patient IDs were checked against development,
the previous evaluation and the donor archives. The limits stayed fixed.

Of 976 remaining S calls across 35 of these patients, 76 passed the gates.
**Zero of 392 V-to-S errors were recovered.** The only relabeling was
p00267 at sample 1,053,421, with an unscored Q reference at both
tolerances. We cannot count it as correct. All per-patient confusion
matrices remained identical at both tolerances. At ±100 ms, S precision
was 243/772 (31.48%), S recall 243/315, V recall 3,597/4,281 (84.02%),
and N recall 156,310/157,170. Coverage remained 32 patients with a
correct V.

The strict rule therefore preserved the scored classes in both samples
but failed to transfer the development improvement. Among the 392
confirmation errors, 329 failed eligibility and 63 entered the
broadened route without clearing the limit. Patient p08868 accounted
for 210 errors. Of these, 207 failed eligibility. The median ratio of
QRS dispersion to neighboring beats was 1.022 in this patient versus
1.540 in p09355. Treating every V as a broad complex misses many of
these cases.

## Sensitivity

The [initial stress analysis](results/cpt-stress.json) retained
73–74 original corrections per single-feature shift without a
confirmed S or N loss. A simultaneous change to both RR ratios,
recovery variation, slope and relative dispersion changed two true
S to V. The [strict arm](results/cpt-strict.json) recovered 63 and
72 V under the two combined perturbations without changing any
other reference class. These are synthetic feature shifts, separate
from waveform validation.

## Exploratory patient-disjoint comparison

After the locked evaluation, a [separate comparison](results/cpt-crossfit.json)
pooled 3,684 remaining S calls across all 174 native patients. Each
of five patient folds took a turn as the test set. For each of the
other four folds, train 192 extremely randomized trees on the remaining
three folds, use the fourth for calibration and predict the test fold.
Use the 42 waveform inputs and the two minimum donor scores. Balance
classes and downweight frequent patient-class pairs by the inverse
square root of their frequency. Each model requires a score above
both 0.5 and the largest calibration negative plus 0.01.

No call received the required four votes. Three votes identified
one reference V in p01357 and one unscored Q in p08600. A single
vote would have flagged 85 calls, comprising 45 V across 14 patients,
19 N, eight S, 11 Q or out-of-coverage calls and two unmatched calls
in covered intervals. This analysis shares the waveform design with
the preceding study. It is exploratory and did not change the frozen
results or the deployed model. Stronger evidence on patients with
little change in QRS shape is needed before automatic relabeling.

## Audit and reproduction

[Initial matrices](results/cpt-results.json), the
[initial patient table](results/cpt-patients.csv) and
[initial events](results/cpt-events.csv) retain the failed comparison.
The [strict summary](results/cpt-strict.json),
[patient table](results/cpt-strict-patients.csv) and
[event ledger](results/cpt-strict-events.csv) use the stricter rule for
all three groups. The [replication matrices](results/cpt-replication.json),
[replication patient table](results/cpt-replication-patients.csv) and
[replication events](results/cpt-replication-events.csv) refer only to
the separate confirmation. In the replication and strict summaries,
`adaptive` denotes the selected strict rule.

Missed and unresolved beats remain in recall denominators. Q and
unmatched calls outside annotation coverage are unscored.
[Raw replay](results/cpt-replay.json) checks every peak and previous
label on the design cases and changed recordings, then verifies
the timestamps of S-to-V changes. Icentia provided no F references
for this comparison. F preservation is unverified.

Rebuild the [preceding stage](beat_context_morphology.md) and its
caches first. Use the same physical lead, patient identifier and
native peak timeline. The offline review command takes no annotations
and reports the initial and strict decisions side by side.

```sh
uv run --locked --group deep python -m scripts.cpt_native
uv run --locked python -m scripts.cpt_cache
uv run --locked python -m scripts.cpt_donors
uv run --locked python -m scripts.cpt_inputs
uv run --locked python -m scripts.cpt_train
uv run --locked python -m scripts.cpt_stress
uv run --locked python -m scripts.cpt_held
uv run --locked python -m scripts.cpt_report
uv run --locked --group deep python -m scripts.cpt_replication
uv run --locked python -m scripts.cpt_strict
uv run --locked --group deep python -m scripts.cpt_replay --development
uv run --locked --group deep python -m scripts.cpt_replay
uv run --locked python -m scripts.cpt_crossfit
uv run --locked python -m pytest -q tests/test_cpt.py
uv run --locked --group deep python -m scripts.cpt_review lead.csv --lead ECG --fs 250 --patient icentia-p09355 --output evidence.csv
```

The confirmation run resumed from the 36 completed native caches
using `scripts.cpt_replication --reuse`. This checks source stamps,
compares each cached waveform and sampling rate with the original,
and repeats scoring and reference-count checks.

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
