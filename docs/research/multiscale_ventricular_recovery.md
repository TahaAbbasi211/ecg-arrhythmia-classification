# Multiscale ventricular detection and RR consensus

The offline research policy recovered all 1,450 annotated V beats
in the development target p02833. One N was called V and 625 V calls
had no usable class label. Only this record activated the sustained
alternating rhythm rule. Its performance has no independent replication.
Production inference remains unchanged.

## Independent results for the final policy

The final policy was fixed before two further screens. The first
yielded 13 patients with lower annotation burden. The second yielded
eight patients with both classes. The pooled counts below describe
these 21 detector failures. Different selection criteria and the
small number of patients limit generalization. The earlier 32-patient
screen informed the final rules and is excluded here.

| Metric at ±100 ms | Previous guarded recovery | Final consensus |
| --- | ---: | ---: |
| Patients with any correct V | 6/20 | 6/20 |
| V recall | 42/379 (11.08%) | 64/379 (16.89%) |
| V precision | 42/50 (84.00%) | 64/72 (88.89%) |
| Patients with any correct S | 4/10 | 4/10 |
| S recall | 24/366 (6.56%) | unchanged |
| S precision | 24/265 (9.06%) | unchanged |
| N recall | 8.91% | unchanged |
| N precision | 99.82% | unchanged |

Three patients gained 22 additional correct V, four more V calls were
unscored, and no new scored error occurred at either matching tolerance.
The largest contributor, p04518, supplied 15 of 22 gains. The paired
95% bootstrap interval for V recall gain was 0–14.83 percentage points.
No patient gained their first correct S or V. The previous false S
calls remained a major limitation. The evidence supports continued
research only.

## What happened on p02833

This recording was a development target. The original single-lead
detector failed, but the normalized redetection grid already contained
a time match for every annotated V. The earlier recovery pipeline
discarded 1,098 of those events, left 282 as X and called 70 S.
An isolated-prematurity rule missed the sustained short-long rhythm.
The new pass uses the fraction of a pair of intervals occupied by
the preceding interval, which is less sensitive to which phase of
the alternating rhythm dominates a running median.

| Stage | Reference V correctly classified | Remaining V errors |
| --- | ---: | ---: |
| [Previous guarded model](patient_invariant_recovery.md) | 0 | 1,450 |
| Preserve all previous S calls | 1,380 | 70 |
| Allow repeated alternating-phase S to V corrections | 1,450 | 0 |

The full rule recovered 1,448 through the recurring pattern and two
consecutive V through the paired-complex check. Of the 79 S calls
changed to V, 70 had V references and nine had Q references. There
were no true S in this recording. One previously missed N was called
V. It was in the same early phase and strongly resembled the alternate
template. Its N reference is retained as an error. Neither rule had
a correct N classification on this recording.

The full timeline had 2,076 V calls. Of those, 1,450 were correct,
one was a false positive, and 625 matched Q. The scored V precision
of 99.93% is 1,450/1,451. It cannot be extrapolated to all 2,076
calls. The result held at both matching tolerances. The initial and final
CSV audits reproduced all 1,165 earlier and 2,820 updated decisions.

## First independent test

Commit `44f3477` fixed the initial rule before scoring. The
[first screen](../../configs/msv.json) used Icentia s00 recordings
p03820–p04639. Rank the 820 distinct patients by V count and take
90, then take the 60 highest S counts among those left, then 50
by the smaller count of S and V. Break ties by ID. Of 200 selected
patients, 32 had fewer than ten original detections per minute.
There were 21 in the V arm, six in the S arm and five in the joint
arm. Selection depends on annotation burden and raw detector yield.
The resulting sample describes a specific failure mode.

| Metric at ±100 ms | Previous | Initial multiscale policy |
| --- | ---: | ---: |
| V coverage | 13/27 | 13/27 |
| V recall | 356/5,830 (6.11%) | 361/5,830 (6.19%) |
| V precision | 356/365 (97.53%) | 361/370 (97.57%) |
| S coverage | 16/23 | 18/23 |
| S recall | 794/3,787 (20.97%) | 871/3,787 (23.00%) |
| S precision | 794/1,013 (78.38%) | 871/1,095 (79.54%) |

Five correct V were gained across two already covered patients.
The 95% patient bootstrap interval for V recall gain was 0–0.26
percentage points. Six patients gained 77 correct S, including first
correct calls for p04115 and p03995. Seven additional S calls lacked
a score. The corresponding interval for S recall gain was 0.17–6.71
points. Of the 77 gains, 57 came from p04332. Four new N to S errors
in this recording lowered its S precision from 92/97 to 149/158.
The fifth extra S false positive was in p03995, with no prior S calls.
The full [initial results](results/msv-results.json) and
[patient counts](results/msv-patients.csv) are preserved.

Without the uncertainty checks the broader proposals gained 146
correct V and made 24 additional V errors, reducing V precision
to 93.83%. Model agreement prevented those errors but also gave
up 141 correct calls. The S proposal check did not prevent the five
new S errors in this sample. No patient in this screen activated
the sustained alternating rhythm override.

### Historical comparison

The initial policy gained 1,596 correct V over 112 historical
patients. Removing p02833 leaves 146 correct V gains across 12
patients with no additional scorable errors. In that subset V
coverage rose from 40 to 44 of 78 and S coverage from 67 to 71
of 88. This is retrospective evidence. The target contributed
90.85% of all additional correct V in the development sample.

## How the second policy was evaluated

The first 32 records then became development data. Commit `407b198`
locked the consensus policy before evaluating the next patients.
For S the new policy requires all three RR estimates to agree,
relative slope within 10% of the normal median and relative amplitude
below 1.15. For V, remove weak peaks from the RR estimator, recover
the interval from each retained candidate to the next strong complex
and reassess previously rejected shapes. The [added rules](../../src/msv_consensus.py)
distinguish rare, tall and broad complexes and use different requirements
for the two V scores, repeated template support and coupling time.
The training sets and weights of the previous models remain unchanged.

On replay of the first 32 patients, V coverage rose from 13/27 to
15/27 and S coverage from 16/23 to 18/23 versus the previous model.
There were 87 additional correct V, 59 additional correct S and
two new S false positives. Of the 87 V gains, 80 came from p04225.
V precision was 98.01% and S precision 79.42%. There were 15
additional unscored V calls and three S. In p04332 the result
was 133/139 correct S versus the earlier 92/97. No patient with
defined baseline precision lost precision on replay.

### Lower-burden confirmation

The [confirmation screen](../../configs/msv-repeat.json) selected
80 more V and 32 more S recordings from the original ranking pool
after removing the first 200. No waveform or patient previously
evaluated was reused. Thirteen qualified, 12 from the V arm and
one from the S arm. See the [paired follow-up](results/msv-followup.json)
and [patient table](results/msv-followup.csv).

| Measure | Previous | Consensus |
| --- | ---: | ---: |
| V coverage | 4/12 | 4/12 |
| V recall | 33/220 (15.00%) | 52/220 (23.64%) |
| V precision | 33/38 (86.84%) | 52/57 (91.23%) |
| S coverage | 1/2 | 1/2 |
| S recall | 3/38 (7.89%) | unchanged |
| S precision | 3/239 (1.26%) | unchanged |

Of 19 new correct V, 15 came from p04518 and four from p04320.
Four more V lacked class scores. The initial variant found 16
of the 19. The 95% recall gain interval for the final rule was
0–21.05 percentage points. Neither variant added a new scorable
error. The previous S performance was very poor. Of 236 S false
positives, 162 were in p03956. Only two patients had any S
references. This screen provided little evidence on S recovery.

### Additional patients with both classes

Commit `b4044bc` defined a separate screen of 360 unused IDs from
p04640 to p04999. The plan was to select 80 s00 recordings with
both S and V, ranking by the smaller reference count. Only 77
qualified. Commit `1063b9d` accepted all 77 before running the
detector screen. The [manifest](../../configs/msv-joint.json),
[results](results/msv-joint.json) and [patient counts](results/msv-joint.csv)
record this change. Neither the encoder nor the recovery thresholds
changed after the lower-burden test.

Eight patients qualified. The final policy added three correct V
in p04660 with no new false or unscored calls. V recall increased
from 9/159 to 12/159 and precision from 9/12 to 12/15. Coverage
remained two of eight for V and three of eight for S. S recall
remained 21/328 and S precision 21/26. The first multiscale policy
added no calls here.

## Method and limitations

1. **Multiscale verification.** Start from the normalized candidate
   times before normal-template rejection. Filter one physical lead
   at 3–16, 7–32 and 15–42 Hz. Measure signal contrast in a ±60 ms
   core against flanking windows and require peak positions to agree
   within 50 ms across bands. The method cannot classify a complex
   missing from this grid.
2. **Patient-specific candidates.** Estimate a normal template
   from at least 25 high-contrast normal proposals. Scale amplitude
   and slope by patient medians. Estimate the center and median
   absolute deviation of the preceding intervals of early V proposals.
   Each query counts similar shapes from up to 256 V seeds, excluding
   itself. Rebuild RR on stronger complexes for S without deleting
   events from the previous prediction timeline.
3. **Uncertainty and abstention.** Ordinary V additions require
   consistent morphology, timing, template support and agreement
   between the previously trained tree model and neural encoder.
   For S, perturb both the amplitude cutoff and the RR median window.
   The first rule requires the central estimate and one other vote.
   Disagreement is a heuristic uncertainty measure. It is not a
   calibrated probability of safety.
4. **Alternation.** Only a high proportion of recurring early
   complexes with support from distinct shapes and repeated timing
   activates the dense route. Inspect paired complexes separately
   when a short interval precedes a pause. The dense rule can
   reclassify S in the premature phase. Use `--preserve-s` to
   disable this override. No rule refers to a specific patient ID.
5. **Scoring.** Match each complete timeline independently at ±100
   and ±150 ms. Count missed references against recall. Exclude Q
   from class scoring and count unmatched calls as false positives
   only inside the annotated intervals used in the earlier study.
   Coverage counts patients with at least one correct call among
   patients with that reference class. Bootstrap recall differences
   over 10,000 paired patient draws, excluding zero-support draws.
   All comparisons preserve N and F prediction columns, class
   supports and review counts per patient. This leaves N and F
   metrics unchanged even when a missed N becomes a false S or V.

The [historical INCART controls](results/msv-controls.json) include
four patients with injected impulses and 134 F references. Both
timelines missed 115 F and left 19 unclassified at ±100 ms. There
were no correct F predictions. These checks show no change and
cannot demonstrate useful F sensitivity. The Icentia samples have
no F references.

## Reproduction

Rebuild the [earlier single-lead caches](patient_invariant_recovery.md#reproduction)
first. Raw recordings and intermediate waveform arrays stay local.
The offline audit needs future context. It takes one lead, uses the
earlier classifier's repeated-channel compatibility input and writes
times on a 360 Hz grid. Use `--initial` for the first policy. Choose a new output file for every audit.

```sh
uv run --locked --group deep python -m scripts.msv_data
uv run --locked python -m scripts.msv_cache
uv run --locked python -m scripts.msv_cache --held
uv run --locked python -m scripts.msv_report
uv run --locked --group deep python -m scripts.msv_repeat
uv run --locked python -m scripts.msv_followup
uv run --locked --group deep python -m scripts.msv_joint
uv run --locked --group deep python -m scripts.msv_controls
uv run --locked python -m pytest -q tests/test_msv.py
uv run --locked --group deep python -m scripts.msv_review lead.csv --lead ECG --fs 250 --patient icentia-p02833 --output audit.csv
```

Data credit goes to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
The Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The separate controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
