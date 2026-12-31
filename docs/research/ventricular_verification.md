# Ventricular morphology verification of S calls

This offline research stage evaluates whether a beat already called S
should be relabeled V. It leaves detection times, the deployed model
and mobile assets unchanged.

## Target and development outcomes

On p00705 the stage recovered all ten V beats previously called S.
The remaining S prediction matched an S reference at both tolerances.
S precision rose from 1/11 to 1/1. The small denominator matters.
S recall remained 1/11. V recall rose from 0/129 to 10/129 (7.75%).
The remaining 119 reference V consisted of 41 unresolved beats and
78 misses. N recall was zero on this difficult record before and after.
The two previous unscored V calls remained unscored.

The 433 previous patients now constitute development data. Among
12,840 residual S calls, 177 met at least one morphology gate. The
frozen thresholds accepted 32 changes, all confirmed V at both
matching tolerances. Results below use ±100 ms.

| Development metric | Previous | With verification |
| --- | ---: | ---: |
| V beats called S | 142 | 110 |
| S precision | 9,947/11,295 (88.07%) | 9,947/11,263 (88.32%) |
| S recall | 9,947/43,185 | 9,947/43,185 |
| V recall | 4,735/38,207 (12.39%) | 4,767/38,207 (12.48%) |
| V precision | 4,735/4,892 | 4,767/4,924 |
| N recall | 179,698/1,642,092 | 179,698/1,642,092 |
| Patients with at least one correct V | 122 | 123 |

The wide route recovered 18 V in p06647, three in p03396 and one in
p07177. The tall route accounted for the ten in p00705. Removing
p06647 leaves 14 corrections. Removing p00705 leaves 22 and the
paired patient bootstrap intervals for the S precision and V recall
gains both include zero. All four patients informed development.

A timing and amplitude comparison recovered 13 V but sacrificed nine
true S and switched five unscored calls. Raising both final thresholds
by another 0.10 retained 31 of the 32 corrections and missed one of
the ten in p00705. No unscored calls changed under the selected policy.

## Natural-signal validation

The first independent screen provided just one V-to-S error, in
p08616. Its QRS amplitude was 1.04 times the patient's median and
its width was 0.89 times the median. Neither morphology route applied.
Nine of 19 patients had S calls. None of the 44 calls passed the
morphology gates. Three were unscored. Both policies achieved S
precision of 33/41 (80.49%), S recall of 33/186, V recall of
1,084/9,916 and N recall of 2,314/69,689. This sample showed no gain.

Because the first screen contained one opportunity, a second
[selection](../../configs/vq-repeat.json) ranked unused records
with at least 100 N, ten V and one S by the product of their S and
V counts. This follow-up was chosen after the first result. The
decision rule and limits stayed fixed. Of 80 screened, nine met the
same recovery criterion. The [replication](results/vq-repeat.json)
contained 46 S calls, four unscored. Neither of the two V-to-S
errors in p06293 had enough matching V proposals. The other error
in p09998 had 12 matching V proposals but only half the normal
amplitude and no excess width. No calls changed. S precision remained
35/42, S recall 35/110, V recall 133/1,027 and N recall 8,084/35,417.

Across the two natural-signal evaluations, **zero of four V-to-S
errors in three patients were recovered**. No changes means no
observed loss, with no evidence of improved independent recovery.
Only four of 10,943 reference V beats were initially called S.
This stage cannot recover missing peaks or resolve rejected beats.
Future evaluation should separately assess atypical low-amplitude
complexes and V beats without a recurring template on new patients.

The separate [impulse experiment](results/vq-stress.json) on 12
patients produced 108 S predictions. Of these, 91 matched S, five
were scored errors and 12 were unscored. None matched V. No call
changed. This challenge tests stability only.

The [opportunity audit](results/vq-opportunities.csv) lists every
previous V-to-S error. Among 110 unresolved development errors,
33 failed quality or anchor requirements, 35 lacked support from
two other V proposals and 22 were neither tall nor wide. Another
16 failed other entry criteria. Only four reached a route and fell
below its threshold. Each beat is counted once in that order.
Lowering the final cutoffs would leave most of the errors untouched.

## Decision rule

The [guarded rhythm classifier](rhythm_regimes.md) supplies the previous
labels. The new stage reuses its peaks and examines only the remaining
S calls. Neither patient ID nor reference annotations enter the decision.
A patient ID is used for upstream split checks. This offline method uses
the whole recording, including later beats.

* Use high-quality regular N proposals from the multiscale grid before
  peak rejection. Remove all queried S positions and require at least
  30 anchors. Compare a 2–35 Hz QRS window from −120 to +160 ms to a
  median shape and a local median using up to 24 anchors on each side.
  Measure amplitude relative to both local and record medians.
* Require short coupling with a longer following interval, a nearly
  compensatory pause, stable timing and agreement with other early V
  proposals. Exclude self-matches. Recurrence requires waveform
  correlation above 0.93 and an amplitude ratio between 0.70 and 1.40.
  Upstream V calls are hypotheses and can share errors.
* The tall route combines excess amplitude, robust deviation and
  recurrence. It requires low timing jitter and rejects high upstream
  S scores. A zero upstream score can also mean the model did not score
  that proposal. The wide route combines relative half-height width,
  height and support from at least five similar V proposals. Both
  scores penalize timing mismatch and cap cluster support.
* For each route, take each patient's largest eligible score on any
  event lacking V confirmation at either tolerance. Include unscored
  events in this risk set. Round the largest patient maximum up to
  the next hundredth and add 0.05. Use strict exceedance of 2.45
  (tall) or 3.07 (wide). Otherwise preserve the S decision.

The [frozen policy](results/vq-frozen.json) in commit `0ce8389` preceded
independent scoring. Inspection of p00705 informed the feature design.
The threshold fit excluded it and used 272 other development patients
with S calls. Only four supplied eligible negative examples for the tall
route and eight for the wide route. In a leave-one-patient-out threshold
refit, four of 26 changes lacked confirmation. Two were actual S in p02982.
One in p02982 and one in p09241 were unscored.
That sensitivity check reuses development features. These empirical
limits do not guarantee a population risk bound.

## Independent sampling and scoring

The [manifest](../../configs/vq.json) excludes 3,376 previous patient
IDs and repeated waveform hashes. Among 7,623 unused Icentia11k s00
records with distinct signals, the screen required at least 100 N
references. It ranked V beats with a short preceding RR and a longer
following RR relative to a 31-interval median. The first 64 records
had both S and V. The next 72 had V. The final 24 were S-rich controls
without V. Reference counts were used only for sampling and evaluation.
The screen enriches for ventricular beats and cannot estimate prevalence.

Of 160 screened patients, 19 met the original recovery criterion of
fewer than ten detected peaks per minute. Six came from the mixed
group, ten from the ventricular group and three from the controls.
All 19 count in the natural-signal evaluation, including records with
no S candidates. A separate exploratory challenge took the first four
non-sparse patients in each ranking and set eight samples at 0.5 through
7.5 seconds to 400, following the historical impulse test. The challenge
compares the two policies on the same perturbed signal.

One-to-one reference matching uses ±100 and ±150 ms. Missed and unresolved
references stay in recall denominators. Q and unmatched peaks outside
annotated regions do not contribute to precision. Confidence intervals
use 10,000 paired patient bootstrap draws with seed 42.

## Audit and reproduction

The [full matrices](results/vq-results.json), [patient counts](results/vq-patients.csv)
and [event log](results/vq-events.csv) preserve both tolerances.
The [raw replay](results/vq-replay.json) re-extracts features from
the original waveforms for every changed patient in the first comparison.
It checks every peak, the original and final labels and all change times.
The four historical INCART impulse controls retained identical matrices.
Their 134 reference F beats included 19 unresolved and 115 missed,
with zero correct F. Icentia supplied no reference F. These results
cannot establish F safety.

Rebuild the [earlier caches](rhythm_regimes.md) first. The review
command takes a single physical lead without annotations and writes
a new CSV. Downloaded waveforms and intermediate features stay local.

```sh
uv run --locked python -m scripts.vq_cache
uv run --locked python -m scripts.vq_development
uv run --locked python -m scripts.vq_train
uv run --locked --group deep python -m scripts.vq_data
uv run --locked python -m scripts.vq_report
uv run --locked --group deep python -m scripts.vq_replay
uv run --locked --group deep python -m scripts.vq_stress
uv run --locked --group deep python -m scripts.vq_repeat
uv run --locked python -m scripts.vq_audit
uv run --locked python -m pytest -q tests/test_vq.py
uv run --locked --group deep python -m scripts.vq_review lead.csv --lead ECG --fs 250 --patient icentia-p00705 --output audit.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
