# Classifying recovered single-lead events with RR and QRS evidence

The final research policy made **23 additional correct S calls** on
two of seven independent patients. No new incorrect N or S calls
were observed among scorable events. The sample is small and 21 of
the 23 gains came from one patient. Both patients already had correct
S calls. The experiment does not establish a general increase in the
number of patients with any S detection. Production is unchanged.

## Paired results at ±100 ms

All rows compare the same selective timeline before and after the
stability checks. Only the last row was held out from rule design.

| Patient sample | S recall | S precision | Added correct S | Patients helped | Added correct N |
|---|---:|---:|---:|---:|---:|
| Previous failures, 22 | 37.65% → 38.81% | 91.02% → 91.27% | 20 | 6 | 14,035 |
| First challenge, 12 | 18.78% → 23.95% | 86.22% → 88.86% | 74 | 5 | 8,118 |
| Separate confirmation, 7 | 50.12% → 51.56% | 97.81% → 97.87% | 23 | 2 | 2,414 |

* **Independent confirmation.** Of 1,606 S references, correct calls
  increased from 805 to 828. The paired 95% bootstrap interval for
  the recall gain was 0 to 5.45 percentage points. Patients p01337
  and p01345 gained 2 and 21 correct S calls respectively. On the
  same seven patients the first rule recovered 27 correct S with
  zero new scorable errors. Stability checks cost four of these
  calls. The stricter policy remains the research default because the
  first rule lost precision for individual patients in the earlier sample.
* **Abstention.** The final policy issued 24 additional S and 2,632 N
  decisions in confirmation. One S and 218 N calls matched Q references
  and cannot be verified. Of 18,231 eligible recovered events, 15,575
  remain unresolved. S calibration error was 1.01% on the 16,134
  non-Q candidates, higher than the 0.39% seen on surrogate calibration
  data. Scores warrant further validation on naturally missed beats.
* **Other classes.** N recall rose from 0% to 10.62% in confirmation
  and N precision reached 99.83%. There were no observed individual
  precision losses for N or S under the final policy at either tolerance.
  V recall remained zero in these severe failures. In confirmation
  none of 1,058 V references received a correct V call. Preserving
  V decisions leaves a large gap. No F reference was available from
  Icentia. Counts of correct additions were unchanged at ±150 ms.

## Why a second policy was evaluated

Commit `712f151` fixed the first policy before scoring the 12 new
patients. S recall rose from 18.78% to 24.72% and precision from 86.22%
to 87.84%. The 85 additional correct S calls included 77 on p00770.
Four N beats and two unmatched peaks were assigned S. Precision fell
on p00770 and p01192. A simple S score threshold of 0.8 would have
added 574 correct S and 84 incorrect S on these patients, and dropped
S precision on the 22 older patients from 91.02% to 84.55%.
Commit `72b8cef` retained these first results.

The follow-up checks the surrounding RR intervals and withholds S
when a verified neighbour is missing from the raw interval sequence.
Require the preceding and following context ratios within 20% of one,
a return ratio below 1.7 and raw versus verified interval differences
below 0.15 cycles on both sides. A supplemental route requires an
initial S prediction, S score at least 0.90, N below 0.15, preceding
ratio below 0.80, return above 1.10, sum above 2.05, low dispersion
and close global, local and slope template agreement. N calls are
unchanged between the policies.

This retained 74 additional correct S with zero additional scorable
errors on the first 12 records. The gain included three S on p00983,
where the previous timeline had no correct S. These results informed
the rule and are now retrospective. Commit `35ad072` fixed the rule
and [second screening list](../../configs/arr-repeat.json) before
testing it on more patients. The [follow-up archive](results/arr-followup.json)
stores both policies and per-patient counts. The second sample repeats
the same selection on 240 additional IDs, p01220 through p01459,
screening the 60 highest S counts for sparse raw detections.

The separate [INCART impulse controls](results/arr-controls.json) cover
134 F references on four previously examined patients. No new class
decisions were made there. V and F prediction columns are protected
by construction. Neither Icentia nor these controls demonstrate useful
F sensitivity. The Icentia references lack F, and the previous model
had zero correct F calls in these controls.

## Patients and reference handling

The comparator is the [selective single-lead recovery timeline](robust_single_lead.md).
Every peak and existing class decision stays in place. Only previously
unresolved X detections added by the recovery pass can change. Coverage
of the detector and unmatched peak counts therefore stay fixed. A
recovered event assigned the wrong class still counts against precision.

* **Surrogate training.** Of 204 previously examined Icentia records,
  182 lacked an active rescue pass. Use the existing raw detector calls
  as potential candidates, temporarily withholding the old timeline
  from the merge step. Apply the same morphology and confidence screens
  before extracting examples. These surrogate examples have a different
  signal distribution from actual rescues. The initial class call
  remains available as a feature. Reference labels are used only for
  supervision, calibration and evaluation.
* **Separation.** Sort these 182 patient IDs. Assign every third ID
  starting with the third to calibration and the rest to fitting. Of
  122 fit and 60 calibration subjects, 109 and 55 contributed scorable
  candidates. The 22 previous rescue patients were used to inspect
  errors and choose thresholds. Their results are retrospective.
* **Independent challenge.** Screen the s00 annotations of patients
  p00740 through p01219. Rank by S count with ID as the tie-breaker.
  Check the top 120 signals and include every record with fewer than
  ten original detections per minute before peak validation. All 12
  selected records count, even when there are no eligible X events.
  The [manifest](../../configs/arr.json) lists counts, source hashes and
  detector yield. No raw waveform hash overlaps the earlier 204. This
  sample specifically measures high S burden with severe detection loss.
  It cannot estimate performance among unselected patients.
* **Scoring.** Match one-to-one within ±100 ms and repeat at ±150 ms.
  Missing references and unresolved events count against recall.
  As in the previous study, Q references participate in alignment only.
  Unmatched calls enter class metrics between flanking annotations
  at most two seconds apart. Report all issued calls separately from
  scorable changes. Compute paired percentile intervals for pooled
  recall differences by resampling patients 10,000 times.

## Recovered-beat model

1. **RR reconstruction.** Use verified additions, including weaker
   neighbours that will remain excluded from automatic classification.
   Estimate a local cycle length over 31 intervals. In two passes divide
   possible two- to four-cycle gaps by their rounded multiplicity if
   the resulting period is within 15% of the estimate. Replace outlying
   intervals outside 78–122% with the estimated period for a 15-interval
   median update. Preserve actual timing and both raw and verified
   interval ratios. No synthetic peak enters the timeline.
2. **Patient templates.** Filter the normalized lead at 4–38 Hz.
   Compare centred, unit-norm ±90 ms complexes with a median reference
   built from regular, recurrent N predictions. Compute global waveform
   and slope similarity, relative amplitude, local similarity and anchor
   counts. Local blocks use up to 256 beats including neighbouring
   context. Require 20 global and 12 local anchors for automatic calls.
   Templates are reset for each recording and use no patient labels.
3. **Calibration.** Train two independent binary histogram gradient
   boosting models with 70 stages on 300,615 events. Downweight large
   patient/class groups using inverse square-root counts. Fit a separate
   logistic transform to each logit on 157,099 held calibration events.
   The N and S scores need not sum to one. The fitted S calibration
   error over ten equal-width bins changed from 0.995% to 0.392%.
   This measures the calibration sample itself. Check transfer separately.
4. **Decisions.** Require local similarity above 0.95 and median RR
   deviation below 8%. For S, require a preceding interval below
   85% of the local cycle, a return above 80%, combined duration above
   1.3 cycles and more than 0.05 cycles away from two. V proposals
   are excluded from this route. Accept S scores ≥0.8 with N below
   0.1. A second route accepts a prior S proposal with S ≥0.65 and
   N below 0.25 when the preceding ratio is below 0.70 and the sum
   below 1.95. For N require a prior N prediction, N score ≥0.997,
   similarity above 0.98, RR deviation below 6% and adjacent intervals
   within 9% and 10% of the reconstructed cycle. Otherwise keep X.

The [frozen classifiers](results/arr-frozen.json) use 25 features.
Tree exports were checked against the fitted estimators. The
[paired summary](results/arr-summary.json) includes a score-only S
comparison, the strict route, S-only classification and the combined
policy. The [per-record counts](results/arr-records.json) retain
class-specific changes and unresolved candidate support.

## Reproduction

Rebuild the previous study's local candidate caches first. The INCART
controls require the historical recordings. All waveform, patient
feature and CSV files stay outside Git.

```sh
uv run --locked python -m scripts.arr_data
uv run --locked python -m scripts.arr_cache
uv run --locked python -m scripts.arr_train
uv run --locked --group deep python -m scripts.arr_cache --fresh
uv run --locked python -m scripts.arr_report
uv run --locked --group deep python -m scripts.arr_repeat
uv run --locked python -m scripts.arr_followup
uv run --locked --group deep python -m scripts.arr_controls
uv run --locked python -m pytest -q tests/test_arr.py
uv run --locked --group deep python -m scripts.arr_review lead.csv --lead ECG --fs 250 --patient icentia-p00422 --output audit.csv
```

The CSV defaults to the stability follow-up. Pass `--policy full` for the first policy. The CSV lists 360 Hz peak positions, previous and current calls,
timing ratios, local template evidence and both scores. This is
offline analysis with future context. One physical lead is repeated
for compatibility with the earlier classifier.

Data credit goes to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
The source is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The model and counts are research derivatives. The separate challenge
uses the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
