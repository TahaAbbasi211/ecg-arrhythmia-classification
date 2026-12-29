# Multi-view morphology for residual S beats called V

The [previous research layer](patient_balanced_dro.md) left 49 S beats
called V in SVDB 852. Local rhythm adaptation brought all 49 into
the candidate set, up from 42. A retrospective rule corrected three.
The original decision rule, frozen in `c431cb7`, changed none in 852.

**Evidence boundary.** The 222 evaluation groups were excluded from
fitting the waveform models and calibration coefficients. They had
appeared in earlier experiments. Their outcomes and the diagnostic
record informed the choice of SVDB scoring method and the extra
consensus rules after evaluation. No new patient cohort validated
those revisions. Deployment files remain unchanged.

## Candidate generation and training

The 401 patient groups follow the prior partition. Of 95 development
groups, 88 supplied 18,739 candidates. Of 83 calibration groups, 77
supplied 26,536. SVDB 852 stays separate. Each record uses both
leads and all retained peaks from the previous research pipeline.

* Keep every prior residual V candidate. Add other retained V beats
  with short coupling or a delayed return relative to a running
  median of 41 RR intervals. Clip the local scale to 65–145% of
  the recording median. The method uses future context and is offline.
* Extract three detrended two-lead waveform windows around each peak.
  At 360 Hz, the half-open offsets are [−92, −24), [−28, 37) and
  [36, 120). Normalize shape and slope separately. Compare the beat
  with other retained beats using the frozen predicted labels. Each
  search excludes the anchor. The joint view combines the three
  shapes with local coupling and return-interval similarity.
* Train five histogram gradient boosting classifiers on 65 features
  or subsets of them. The branches cover pre-QRS, QRS, post-QRS,
  joint neighbours and the complete feature set. All use rhythm
  context. Training weights scale with the inverse square root of
  each patient's candidate count. The JSON tree replay is checked
  against scikit-learn during fitting.
* Combine branch logits with weights that decrease with distance
  from their median. Fit regularized logistic calibration with equal
  patient mass, separately for inherited and added candidates. The
  SVDB fits shrink toward pooled fits. Only inherited candidates have
  a prior score. Score spread is the standard deviation of the five
  branch probabilities after clipping logits to [−8, 8].
* Subtract 1.25 times that spread from the stacked probability for
  the locked decision. Each of four cutoffs is at least 0.71 and
  exceeds the highest negative confidence by 0.01, capped at 1.
  Training, calibration and patient-omitted calibration scores enter
  the maximum. These empirical cutoffs carry no formal risk guarantee.

## Candidate coverage and decisions

The table uses a 100 ms matching tolerance. The revised correction
counts were identical at 150 ms. S errors covered count reference S
beats in the candidate grid. A patient benefits only when an automatic
change actually corrects an error.

| Group | Windows | Candidates before → after | S errors covered | Locked corrections | Revised corrections | Patients helped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 222 held groups | 833 | 8,896 → 78,896 | 237 → 467 | 4 | 9 | 3 |
| Held excluding s3077 | 830 | 8,793 → 78,792 | 138 → 367 | 2 | 7 | 2 |
| Held SVDB, 18 groups | 18 | 1,259 → 2,269 | 67 → 80 | 2 | 7 | 2 |
| LTSTDB, 80 groups | 258 | 459 → 2,530 | 114 → 152 | 2 | 2 | 1 |
| SVDB 852 diagnostic | 1 | 73 → 93 | 42 → 49 | 0 | 3 | 1 |
| Prior temporal check, six returning groups | 70 | 3,103 → 21,949 | 6 → 15 | 0 | 0 | 0 |
| Full archive including development | 1,518 | 33,424 → 124,264 | 1,709 → 2,643 | 211 | 223 | 14 |

Rows overlap. The held cohort includes 691 historical windows, 72
previous follow-ups and the 70 returning-patient hours. In these
833 windows, groups with any candidate increased from 53 to 176.
Groups with an eligible S error increased from 14 to 46. This came at
the cost of scoring 70,000 extra candidates. Three of the nine held
corrections required that expansion, all in SVDB 844. SVDB 892
contributed four and LTSTDB s3077 contributed two. The locked variant
had helped only 892 and s3077. The earlier 691-window benchmark
improved from 459 errors to 450. The full held cohort went from
479 to 470 and held SVDB from 81 to 74.

Every revised change across the archive addressed a reference S beat
called V. No N, V or F beat was incorrectly changed at either tolerance.
No window or patient had a measured class regression. On the 833
windows S precision rose from 52.229% to 52.252%, S recall from 54.323%
to 54.372% and V precision from 81.261% to 81.269%. V recall remained
92.024%. The changes were small and concentrated in three patients.

## Retrospective SVDB rules and controls

After seeing the initial results, we retained the locked flags and
tested an additional rule only in SVDB. It requires a five-view mean
above 0.30, spread below 0.25, and agreement of QRS and joint neighbour
votes, with separate cutoffs for short runs and longer pauses. The
[rule implementation](../../src/mve_consensus.py) uses the database
prefix and no record-specific conditions.

In 852 the pause route selected samples 157330 and 461906, and the
short route selected sample 551064 from the added grid. The samples
are at 360 Hz. S F1 rose from 0.7401 to 0.7466. The three view means
were 0.328, 0.364 and 0.382. These are exploratory decisions with
substantial uncertainty.

* Simultaneously tightening the SVDB consensus criteria by 0.05
  removed all three corrections in 852. Loosening by 0.05 retained
  them and incorrectly changed three N in 852 and three V elsewhere.
* Removing the explicit spread penalty from the locked decision
  recovered 121 held S but changed six N and eleven V incorrectly.
* Restricting the revised decision to the prior grid recovered six
  held S in two patients and two S in 852.

## Paired probability calibration

Use the identical inherited candidates for every before/after score.
Each participant has equal weight. ECE uses ten equal-width bins.
The stacked method was fixed before evaluation. The revised score
uses the arithmetic mean of branch probabilities in SVDB and the
stacked score elsewhere. The locked flags still use the stacked score.

| Cohort and score | Patients | Candidates | ECE | Brier | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held SVDB prior | 11 | 1,259 | 0.09215 | 0.09377 | 0.29942 |
| Held SVDB stacked | 11 | 1,259 | 0.12858 | 0.11530 | 0.34471 |
| Held SVDB revised | 11 | 1,259 | 0.02430 | 0.06138 | 0.21418 |
| Held overall prior | 53 | 8,896 | 0.06602 | 0.06232 | 0.20719 |
| Held overall revised | 53 | 8,896 | 0.04212 | 0.04906 | 0.17664 |
| 852 prior | 1 | 73 | 0.48902 | 0.48371 | 1.42261 |
| 852 revised | 1 | 73 | 0.52044 | 0.50696 | 1.66863 |

The initial SVDB stack worsened all three metrics. The revised mean
improved Brier in seven of eleven patients. In a sensitivity check,
selecting among prior, stack and mean by Brier on the other ten patients
favoured the mean in all eleven splits. Excluding any one patient left
a Brier change between −0.03666 and −0.01795. The paired 10,000-draw
patient bootstrap interval was −0.07157 to −0.00125. The comparison
itself was retrospective, so this interval omits selection uncertainty.

**Calibration worsened in 852** despite the three corrections. On the
1,010 additional held SVDB candidates, the mean scored 0.04036 Brier
and 0.06181 ECE. These candidates had no previous probability. The
next check should use previously unseen patients, with these rules
fixed and a separate count of corrected patients, before considering
any deployment.

## Reproduction

Start from the [prior caches](patient_balanced_dro.md#reproduction)
and original waveform windows, including the verified AF prefixes and
LTSTDB segments. Keep raw signals and CSV files local. Run from a
scratch checkout with the locked training dependencies.

```sh
uv run --locked python -m scripts.mve_cache
uv run --locked python -m scripts.mve_train
uv run --locked python -m scripts.mve_report
uv run --locked python -m scripts.mve_sensitivity
uv run --locked python -m pytest -q tests/test_mve.py
uv run --locked --group deep python -m scripts.mve_review signal.csv --leads A B --fs 128 --patient svdb-852 --output audit.csv
```

Use the actual lead order, sampling rate and canonical group ID. The
review program refuses fitting and calibration IDs and writes a new
file. It exposes candidate source, prior probability when available,
both ensemble scores, spread, original cutoff and flag, retrospective
route and final research decision. Direct replay of 852 matched all
2,670 positions and prior labels, plus scores, flags, routes and final
decisions for all 93 candidates.

The repository includes [frozen trees](results/mve-frozen.json),
[window counts](results/mve-records.json), [paired metrics](results/mve-summary.json)
and [omission checks](results/mve-sensitivity.json).
