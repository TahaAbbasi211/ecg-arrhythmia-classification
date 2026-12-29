# Patient alignment, Group DRO and adaptive prototypes for single-lead recovery

## Independent findings

Across two new screens, the same fixed V rule recovered 16 additional
correct V beats in nine patients. Four of those patients had no correct
V previously. The S timing rule changed between screens, so only
the second screen tests the final S rule independently. S recall
improved slightly there, without reaching another patient. The
research code runs offline. Production inference is unchanged.

| V result across both screens | Previous refined | Adaptive |
| --- | ---: | ---: |
| Patients with a correct V among 39 with V | 12 | 16 |
| Correct V | 554 | 570 |
| V precision | 554/563 (98.40%) | 570/579 (98.45%) |
| V recall | 554/5,360 (10.34%) | 570/5,360 (10.63%) |
| Largest share of recovered V | 16.97% | 16.49% |
| Correct V after removing one largest contributor | 460 | 476 |

This pooled comparison describes 51 detector failures from two
differently enriched sets. The V path was fixed before both screens.
Four additional V proposals lacked scorable labels. The improvement
in concentration is small and varies widely between samples.

### Independent confirmation after the S timing change

Eleven of 96 new S-enriched patients qualified. Results at ±100 and
±150 ms agreed. Precision did not fall for any patient with defined
baseline precision. No new call was incorrect or unscored.

| Measure | Previous refined | Final adaptive |
| --- | ---: | ---: |
| Patients with a correct S | 10/11 | 10/11 |
| S precision | 780/799 (97.62%) | 782/801 (97.63%) |
| S recall | 780/3,124 (24.97%) | 782/3,124 (25.03%) |
| Patients with a correct V | 2/6 | 3/6 |
| V precision | 85/88 (96.59%) | 86/89 (96.63%) |
| V recall | 85/1,200 (7.08%) | 86/1,200 (7.17%) |
| N precision | 8,825/8,873 (99.46%) | unchanged |
| N recall | 8,825/42,849 (20.60%) | unchanged |

The new S calls came from p03718 and p03471. Five patients gained
correct S over the original RR timeline, up from four, but the
only patient still lacking a correct S, p03458, remained uncovered.
The initial policy added five correct S in this sample. The stricter
rule gave up three of them in p03718. That patient still accounted
for 83/86 V recoveries (96.51%). The additional V was the only
reference V for p03502. The 95% patient bootstrap intervals for
recall gain included zero for S (0–0.90 percentage points) and V
(0–8.33 points). The sample is too small to establish reliable
gains across patients.

## First independent screen

The first adaptive rule and the [earlier refined rule](ventricular_recovery.md)
were compared on 40 of the 320 screened patients. Nineteen qualified
in the joint arm, 13 in the V arm and eight in the S arm. Both
matching windows produced the same class counts.

| Measure | Previous refined | First adaptive |
| --- | ---: | ---: |
| Patients with a correct V | 10/33 | 13/33 |
| V recall | 469/4,160 (11.27%) | 484/4,160 (11.63%) |
| V precision | 469/475 (98.74%) | 484/490 (98.78%) |
| Patients with a correct S | 20/29 | 20/29 |
| S recall | 1,002/5,905 (16.97%) | 1,010/5,905 (17.10%) |
| S precision | 1,002/1,365 (73.41%) | 1,010/1,375 (73.45%) |
| N recall | 7,269/139,807 (5.20%) | unchanged |
| N precision | 7,269/7,280 (99.85%) | unchanged |

V gains were distributed across eight patients. Three received
their first correct V. None of the 15 additional scored V calls
was incorrect. Four other V calls were unscored. The largest share
of recovered V fell from 94/469 (20.04%) to 94/484 (19.42%).
After excluding one of the two tied largest contributors, 390 V
recoveries remained, up from 375. No V was recovered for p02833
despite 1,450 V references. The 95% patient bootstrap interval for
V recall gain was 0.12–0.87 percentage points.

The first adaptive rule improved S counts in five patients with
existing correct calls. Its ten additional scored S calls included
eight true positives and two N beats previously classified X.
Two more were unscored. The 95% interval for S recall gain was
0.03–0.29 percentage points. Precision fell in p02733 and p02635.
The pooled S precision remained below the older RR-only baseline
of 73.93%. These results are preserved in commit `5433d85`.

The same V counts resulted when omitting prototype verification.
That alternative added 15 correct and one incorrect S relative to
the previous refined rule. Removing the extra budget limits while
keeping the bank added 40 correct V, 14 correct S and eight incorrect
S. Neither alternative increased the number of patients with at
least one correct S. Prototype verification helped S precision on
development data but the same advantage did not carry over here.

### Revisiting the original five patients

On the historical subset where p02173 had contributed 55 of 58
recovered V, the model retained those 55. It recovered five more
in p02260 and two in p02071. The largest share fell from 94.83%
to 84.62% (55 of 65) and one additional patient gained V coverage.
One new V call lacked a usable label. This is a retrospective check.
The distribution in the first independent screen was much less
concentrated even before the change.

### Timing change after the first screen

Both new N to S errors had preceding RR ratios near 0.77. Commit
`a247081` required a ratio below 0.75 for **new S proposals only**,
after ranking. Rejected calls do not free up slots for weaker
proposals. Earlier S classifications and all V calls stay fixed.
Replaying the 40 patients removed both new errors, retained five
of eight additional correct S calls in four patients and left one
new S unscored. Precision was 1,007/1,370 (73.50%) and recall
1,007/5,905 (17.05%). This sample informed the change. It cannot
independently confirm the S result. On the 61 older patients,
the additional S gains fell from 13 to ten.

The [confirmation screen](../../configs/pim-confirm.json) ranks
400 further s00 recordings from p03420 to p03819 by S count and
takes the top 96, with ties broken by ID. The same detector criterion
and scoring rules apply. See the [paired follow-up counts](results/pim-followup.json)
and [patient table](results/pim-followup.csv). In these files
`development` denotes the 61 historical patients and `held` the
40 used to evaluate the first prototype policy. Only `confirmation`
is independent for the timing change. The CSV audit uses this
stricter rule by default. Pass `--initial` for the first policy.

## Development replay of the first prototype policy

These records informed the choice of thresholds and budgets. They
include the five patients previously used as the independent screen
for [ventricular recovery](ventricular_recovery.md). Every earlier
confusion matrix was reproduced before applying the new rule.

| Rule on 61 recordings | Correct V added to RR | Patients gaining V | V precision | Correct S added to RR | Patients gaining S | S precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous refined | 594 | 18 | 97.54% | 55 | 15 | 93.88% |
| Encoder without prototype checks | 633 | 24 | 97.69% | 75 | 21 | 93.76% |
| Prototype checks without further limits | 816 | 24 | 98.19% | 108 | 18 | 94.04% |
| Adaptive with limits | 626 | 24 | 97.66% | 68 | 18 | 93.92% |

The full rule added 32 correct V across 13 patients and 13 correct S
across nine compared with the previous refined rule. Six patients
received their first correct V. None received their first correct S.
The largest V contribution fell from 16.16% to 15.34% of recovered V.
Removing the largest contributor leaves 530 correct V recoveries,
up from 498. Five additional V calls were unscored. No new scorable
errors occurred at either matching tolerance.

Omitting prototype verification introduced four N to S errors and
lowered individual S precision for two patients. Removing the extra
limits while keeping verification allowed 190 more correct V and 40
more correct S than the capped version. The top contributor then
accounted for 259/816 V and 64/108 S. The limits trade recall for
a smaller share of calls from high-burden recordings. They cannot
guarantee more patients with correct calls.

## Training and prototype checks

* **Input and separation.** Reuse the earlier redetection grid and
  [surrogate training examples](ventricular_recovery.md). The encoder
  saw 181,990 events from 122 patients. A disjoint 60 patients supplied
  250,830 calibration events. Its 20 inputs include local RR ratios,
  width and slope relative to normal beats, energy and similarity
  to patient templates. Absolute amplitude, patient ID and previous
  class calls are excluded from the encoder. The downstream rule
  uses the earlier calls and confidence scores.
* **Patient alignment.** A 40-unit tanh layer feeds a 12-dimensional
  tanh representation and a three-way head for S, V and background.
  The latter includes normal and unmatched training examples.
  Within each class, penalize variance of the patient centroids
  for groups with at least 15 events. This encourages similar
  representations across patients. It cannot prove invariance.
* **Group DRO.** Each group is a patient and class pair. Allocate
  60% of the objective to background, 20% each to S and V. Start with
  equal group weights within a class, tapering groups below 15 events.
  At each full-batch update, tilt weights exponentially toward groups
  with higher log loss, clipping log tilts to ±1.4 and renormalizing
  within class. Use an alignment coefficient of 0.35 and 90 AdamW
  steps with seed 42. Calibrate S and V separately using logistic
  regression on one-vs-rest margins. The [frozen model](results/pim-frozen.json)
  includes all transforms for inference without a training runtime.
* **Adaptive mining.** Learn up to four centers per patient and
  class partition. Split sufficiently variable codes at the median
  along the leading principal direction. Require three examples per
  center. Mine hard background examples separately. The [bank](results/pim-bank.json)
  includes 485 background centers from 122 patients, 176 S centers
  from 83 and 90 V centers from 48. A query uses only the nearest
  center per training patient, then the five closest distinct donors
  per class. Form a weighted local centroid with radius set by the
  fifth donor. Average centroid distance and mean donor distance.
  Require proximity in absolute terms and a margin over both other
  classes. New patient labels never update these centers.
* **Decision protection.** The [decision rule](../../src/pim_policy.py)
  requires stable neighboring intervals, agreement with earlier
  proposals and class-specific waveform evidence. Keep every earlier
  classified event. Only a previously rescued X or an isolated new
  peak can be added. Limit additions to four S and eight V per
  recording within the original 24 S and 96 V budgets. The ablation
  without limits retains the previous predictions and ignores both
  limits for the new proposals.

### What the training components changed

The [matched training runs](results/pim-ablation.json) use the same
input scaling, seed, architecture and number of updates. A full retrain
reproduced the frozen weights. The following descriptive results use
calibration patients with at least ten positive and ten negative
examples per task. The dispersion measure is the mean coordinate
variance of positive patient centroids. AUC is computed within each
patient and averaged with equal weights.

| Training | S dispersion | S mean AUC | S 10th percentile AUC | V dispersion | V mean AUC | V 10th percentile AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced | .174 | .950 | .900 | .161 | .972 | .939 |
| Group DRO | .170 | .960 | .870 | .146 | .978 | .948 |
| Alignment | .058 | .954 | .905 | .062 | .969 | .930 |
| Both | .047 | .944 | .909 | .054 | .969 | .904 |

The combined loss reduced dispersion for the 35 S and 17 V patients.
It reduced mean AUC for both classes relative to balanced training.
Group DRO alone had the highest V AUC at the 10th percentile.
The held screen tests the frozen pipeline as a whole. It does not
isolate the effect of individual losses on recovered beats.

## Evaluation protocol

Commit `c3244cb` fixed the encoder, prototypes, thresholds and
[selection](../../configs/pim.json) before scoring the new outcomes.
Rank 1,040 Icentia s00 recordings from p02380 through p03419 by
the smaller of the two reference counts. Take 160 with both classes,
then the 80 highest V and 80 highest S counts among remaining records
in that order. Break ties by ID. Exclude prior IDs and duplicate
waveform hashes. Class counts therefore influence inclusion. No
reference labels enter feature extraction, prototype retrieval or
inference. Evaluate every selected recording with fewer than ten
original detections per minute. Include patients even if the second
detector returns no candidates. Results describe this enriched
failure subset only.

The [patient table](results/pim-patients.csv) and [full results](results/pim-results.json)
include both ±100 ms and ±150 ms one-to-one matching. Missed references
remain in recall. Q matches have no class score. Unmatched peaks count
as false positives only in intervals covered by annotations no more
than two seconds apart. Report new calls outside class scoring
separately. Check N, F and review columns and reference support
patient by patient. A patient gains coverage when their first true
positive appears. Recovery concentration measures the share of
correct additions over the original RR timeline, so it remains
comparable to the earlier 55/58 result. Recall changes compare with
the immediate predecessor and use 10,000 paired patient bootstrap
draws, omitting draws with no class support.

There are no F references in this Icentia sample. The four historical
[INCART impulse controls](results/pim-controls.json) reproduced
the previous matrices at both tolerances. Among 134 F references,
neither rule correctly classified any. At ±100 ms, 19 remained
unclassified and 115 were missed. These synthetic stress controls
provide no evidence of useful F sensitivity.

## Reproduction

Rebuild the previous [recovery caches](ventricular_recovery.md#reproduction)
first. Source recordings stay in the local data cache. The CSV audit
uses future context and feeds a repeated single lead to the earlier
classifier. It reports positions on a 360 Hz grid. The example uses
a 250 Hz input. Use a new output file for each audit.

```sh
uv run --locked --group deep python -m scripts.pim_train
uv run --locked python -m scripts.pim_mine
uv run --locked --group deep python -m scripts.pim_ablation
uv run --locked --group deep python -m scripts.pim_data
uv run --locked python -m scripts.pim_report
uv run --locked python -m scripts.pim_patients
uv run --locked --group deep python -m scripts.pim_confirm
uv run --locked python -m scripts.pim_followup
uv run --locked --group deep python -m scripts.pim_controls
uv run --locked python -m pytest -q tests/test_pim.py
uv run --locked --group deep python -m scripts.pim_review lead.csv --lead ECG --fs 250 --patient icentia-p02260 --output audit.csv
```

On p02260, all 5,614 prior and 5,619 adaptive timeline decisions
from the CSV audit matched the cached evaluation.

Data credit goes to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
The Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The separate controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
