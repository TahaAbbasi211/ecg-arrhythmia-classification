# Isolated S calls and multi-scale verification of ventricular morphology

The [previous stage](morphology_consensus.md) left one ventricular
beat classified as S in p06042 and 39 in p04608. The new stage
corrected **one of one** and **18 of 39**, respectively. These
recordings informed the design. Both were excluded from the new
prototype bank and negative score calibration. They belong to the
development cohort. No peaks were added or moved.

## What changed

* In p04608, 33 of the 39 V errors lacked an exact timestamp match
  on the upstream proposal grid. The new stage associates the nearest
  proposal within seven samples at 360 Hz (19.4 ms) while preserving
  the original scoring timeline. All 18 corrections in this recording
  required nonzero alignment tolerance. V recall rose from 0/266 to
  18/266. The 224 V beats classified as N were outside the scope of
  this intervention. Of the 21 residual V-to-S errors, 19 had a pause
  of 950 ms or less. The other two had preceding intervals below 350 ms.
* In p06042, the error at sample 575720 had no similar recurring
  complex with compatible timing and no timing peer within 30 seconds.
  However, 34 of 36 timing peers across the record had upstream V
  proposals. The minimum short, wide and slope correlation to a local
  V proposal was 0.864. Cross-patient distances favored S (0.333)
  over V (0.605). The isolated score was 0.853 against a limit of 0.80.
  V recall rose from 23/59 to 24/59. The other S call matched N and
  remained unchanged. There were no reference S beats on this patient.
  This single result cannot establish that overriding disagreement is
  reliable on other patients.

## How decisions are made

1. Start from the preceding model's S calls. Use safe proposals with
   a complete waveform window. Filter at 1.5–40 Hz, sample at 250 Hz
   and recenter within 20 ms. Compare a 128 ms QRS window, its slope,
   and a 384 ms window with local regular beats and the best wide-window
   V match. Exclude the query from both reference sets. The pause estimate
   uses the next proposal at least 360 ms later to skip close deflections.
2. Build [prototypes](results/ibv-bank.json) from development proposals
   with the same N, S or V reference at both matching tolerances. Exclude
   residual S timestamps and the two design patients. Sample up to 15
   examples per patient and class. Fit up to three centers by farthest
   point selection and coordinate-wise medians on shape, normal-template
   residuals, amplitude and RR features. There are 681 N, 383 S and
   429 V centers from 310 patients. Exclude the query patient's centers
   at retrieval. Average the nearest distances from four distinct other
   patients per class. The margin is `min(dN, dS) − dV`.
3. Require a usable alignment, band score above 3, inter-band jitter
   below 60 ms and a preceding interval over 350 ms. For displaced
   upstream V proposals require large amplitude, separation from the
   normal template, a pause above 950 ms and 1.6 times the preceding
   interval, close short and wide V matches, and margin above 0.05.
   For recurrent upstream S proposals require at least five timing-compatible
   V peers, agreement above 0.95 across all three comparisons, reduced
   normalized slope variation, and margin above 0.01.
4. For isolated upstream S proposals require no matching morphology
   among timing peers, no timing peer within 30 seconds, regular nearby
   intervals, a near-compensatory cycle and at least five compatible
   V proposals. Use the minimum of the three V similarities plus
   `0.25 × (smoothed V fraction − 0.75) + 0.2 × min(margin, 0)`.
   Only scores above 0.80 change the label. This is an offline analysis
   that uses future beats. No reference labels enter inference.

[Commit 9385df6](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/9385df6)
froze the [limits](results/ibv-frozen.json), archive and selection code
before independent scoring. Thresholds were developed by inspecting
development outcomes. The calibration check raises each limit when
necessary to clear the largest eligible negative score outside both
targets by at least 0.002. The three routes had **zero, one and seven**
eligible negatives, including unscored calls. All limits stayed at
their design values. This provides very limited evidence about risk.

## Development results

The previous 501 development and 22 evaluation patients were pooled
for this stage. Of 12,993 S calls in 314 patients, the method changed
27 to V in five patients. Only 37 calls in 12 patients passed the
entry criteria. Each change matched a reference V at both
tolerances. Outside the targets it recovered six in p04084, one in
p01204 and one in p04447. No N, S or unscored calls changed.

| Development metric at ±100 ms | Previous | Adaptive |
| --- | ---: | ---: |
| V called S | 99 | 72 |
| Patients with at least one correct V | 183 | 185 |
| S precision | 10,081/11,416 (88.31%) | 10,081/11,389 (88.52%) |
| S recall | 10,081/43,660 | 10,081/43,660 |
| N recall | 240,422/1,973,894 | 240,422/1,973,894 |
| V recall | 6,917/54,420 (12.71%) | 6,944/54,420 (12.76%) |
| V precision | 6,917/7,174 | 6,944/7,201 |

[Single-donor removal](results/ibv-stress.json) retained all 19 target
corrections across 310 deletions per beat. Of the eight other corrections,
three were lost in one to three trials each. These deletions also
activated one additional V in two trials and one unscored call in four.
Only the new retrieval bank changed in this check. Lowering the absolute
pause requirement from 950 to 900 ms added eight confirmed V and five
unscored changes. Those changes are excluded from the primary results.

Requiring exact alignment left only nine corrections. Requiring a
positive cross-patient margin for every route retained 26, losing
p06042. Adding 0.025 to all score limits retained 24. With only
local evidence there were 28 confirmed corrections and one unscored
change. The 95% paired patient bootstrap intervals for S precision
and V recall gains both include zero after removing the two design
cases (10,000 draws, seed 42).

## Patient-independent evaluation

The [primary screen](../../configs/ibv.json) used 160 new Icentia
s00 patients with no earlier patient or waveform hash overlap. The
existing annotation enrichment protocol selected 64 mixed, 72
ventricular and 24 S controls. Of these, 11, eight and four met
the original requirement of fewer than ten detected peaks per
minute. These results apply to the selected cohort only.

All 23 eligible recordings underwent paired evaluation. Fourteen
patients had 74 S calls, including eight unscored calls. No call
passed the new gates. No V was called S at either matching tolerance,
so **the primary sample could not test recovery of this error type**.
The matrices for each patient were identical before and after.
At ±100 ms, S precision was 46/66, S recall 46/140, N recall
10,016/76,881 and V recall 48/333. Eleven patients had a correct V.

### Supplementary segment screen

After seeing zero opportunities in s00, we extended the evaluation
to [later segments](../../configs/ibv-followup.json) of the same
screening pool. The model remained frozen. For each person, select
one available segment from s01–s04 by descending count of reference V
beats with short-long timing, breaking ties by total V count and
then earliest segment. Exclude duplicate hashes and apply the same
sparse detection requirement. All 160 had an available segment.
The original detector returned
3,226–11,960 peaks per segment. None met the sparse requirement,
so there were [zero paired sparse follow-ups](results/ibv-followup.json).

### Exploratory transfer to non-sparse recordings

The sparse pipeline cannot obtain its usual second set of proposals
on these segments. To test the same thresholds and prototypes on a
different input, we separately evaluated the eight highest short-long
V counts and four highest S counts among V-free records. The
[native transfer experiment](results/ibv-transfer.json) uses the existing
single-lead baseline's own peak times and labels as proposals. It
derives quality and multi-scale measurements from the waveform. An S
query is necessarily an upstream S here, so the displaced V route
cannot activate. This is a separate comparator and input distribution.
Do not pool this exploratory analysis with the primary sample.

One patient (p05315) also appeared in the primary evaluation. Of 190
S calls across 11 of the 12 recordings, seven passed the new gates.
Two V-to-S errors on p10432_s04 were corrected at samples 329204
and 331869 (360 Hz). A third change on p01773_s04 at sample 1365787
was unscored at both tolerances. It contributes no confirmed gain.
No scored N or S was lost. All eight V-positive patients already
had a correct V, so patient coverage stayed at eight.

| Non-sparse transfer metric at ±100 ms | Native baseline | With verification |
| --- | ---: | ---: |
| V called S | 14 | 12 |
| S precision | 93/138 (67.39%) | 93/136 (68.38%) |
| S recall | 93/187 | 93/187 |
| N recall | 41,409/42,811 | 41,409/42,811 |
| V recall | 5,894/6,371 (92.51%) | 5,896/6,371 (92.54%) |

Both corrections remained at ±150 ms. Given the single contributing
patient, one unscored change and the different input grid, these data
do not establish an independent improvement for the sparse pipeline.
Of the 12 remaining errors, four were in p07908, four in p10432,
three in p01773 and one in p10400. In p07908, three usable queries
had strong local timing support but negative retrieval margins. The
fourth was too close to the start for the full context check. A
follow-up should test low-amplitude morphology on separate patients
and check whether local timing support offsets retrieval disagreement
without changing unscored beats.

## Audit and reproduction

The [full comparison](results/ibv-results.json), [patient table](results/ibv-patients.csv)
and [event ledger](results/ibv-events.csv) cover one-to-one reference
matching at ±100 and ±150 ms. The ledger contains every previous
V-to-S error and all changes. The previous S column was verified
against the aligned labels. New timelines also underwent full
rematching. Missed and unresolved beats count in recall denominators.
Q and unmatched calls outside annotated intervals are unscored.

[Raw replay](results/ibv-replay.json) checks the peak sequence, both
label sequences and the times of changes on affected recordings.
The four historical INCART impulse controls retained identical
matrices. Their 134 F references included 19 unresolved and 115
missed beats with zero correct F. Icentia supplied no F annotations.
F performance remains unverified.

Rebuild [previous caches](morphology_consensus.md) first.
The offline review command uses one physical lead and its patient
identifier for upstream donor exclusion. It uses future beats and
does not consume reference labels. The deployed model and mobile
assets remain unchanged.

```sh
uv run --locked python -m scripts.ibv_cache
uv run --locked python -m scripts.ibv_train
uv run --locked --group deep python -m scripts.ibv_data
uv run --locked python -m scripts.ibv_report
uv run --locked --group deep python -m scripts.ibv_replay --development
uv run --locked --group deep python -m scripts.ibv_replay
uv run --locked python -m scripts.ibv_stress
uv run --locked --group deep python -m scripts.ibv_followup
uv run --locked --group deep python -m scripts.ibv_transfer
uv run --locked python -m pytest -q tests/test_ibv.py
uv run --locked --group deep python -m scripts.ibv_review lead.csv --lead ECG --fs 250 --patient icentia-p06042 --output review.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
