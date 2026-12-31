# High-variability rhythm correction

This offline single-lead study extends the [guarded S-to-N policy](adaptive_expansion.md).
It operates on the same peaks, including unresolved beats, and can only change
an existing S label to N. It uses future observations. It runs separately
from the production classifier and mobile application.

## Development records

Both targets came from the previous replication. Their labels informed
feature design and the choice of gates. Both were excluded from the new
cutoff calculation. Neither provides independent evidence for this study.

| Record | N called S before | N called S after | Confirmed N corrections | Other switches without usable reference | V still called S |
| --- | ---: | ---: | ---: | ---: | ---: |
| p10915 | 151 | 23 | 128 | 27 | 1 |
| p10602 | 160 | 31 | 129 | 3 | 1 |
| Total | 311 | 54 | 257 | 30 | 2 |

The two targets had no reference S. Their N-to-S errors fell 82.64%.
Counting the two V-to-S errors as well gives 313 to 56 total scored
false S calls. The numerator of S precision remains zero for these
two patients. Raw signal [replay](results/hvr-replay.json) reproduced
every peak and both labels on 4,898 and 5,722 calls, respectively.

The 360 development records include both prior evaluation groups.
Twenty-two patients had eligible calls. The policy changed 431 calls
in seven patients. Of these, 389 matched N at both ±100 and ±150 ms,
including 132 outside the two targets. The other 42 were unscored.
Matched S, V and F losses were zero. At both tolerances the pooled
S precision rose from 9,584/11,259 (85.12%) to 9,584/10,870 (88.17%).
Recall remained 9,584/41,379 for S and 4,509/34,910 for V. N recall
rose from 160,816 to 161,205 correct out of 1,356,981. The denominator
includes missed and unresolved beats. The previous 1,450 correct V in
p02833 and 233 correct S in p09770 were retained.

No development Icentia patient had reference F. On the four historical
INCART impulse controls, 19 reference F were unresolved and 115 missed,
as before. Unchanged predictions here cannot establish F detection ability.

## Decision and calibration

1. **High variability.** The previous gate required median scatter below
   0.10. The [new branch](../../src/hvr.py) considers the complementary
   range when at least 12 S remain and the timeline has at least 385 peaks.
   In contiguous 128- and 384-interval windows, divide RR by its median.
   Measure the narrowest band containing one fifth of the observations.
   Repeated coupling narrows this band. Penalize the strongest absolute
   normalized lag covariance at lags 1 through 5 after clipping RR ratios
   to 0.45–1.65. Also penalize median absolute deviations above 0.22.
2. **Local gates.** Require positive rhythm evidence at both scales,
   a valid segment, QRS correlation above 0.95, no earlier protection,
   and a low upstream S score. The local scatter floor is the larger of
   0.085 and 55% of patient median scatter. The incoming RR ratio must lie
   within 0.15 of the patient median and within (0.45, 0.85). RR below
   0.32 s is excluded. Below 0.38 s, template agreement must also be
   positive. Avoid the first and last 16 peak positions.
3. **Patient uncertainty.** Use 20% of each window score plus 60% of
   the patient median long-window score and a bounded adjustment for
   pre-QRS similarity. Recompute the patient contribution with each
   contiguous quarter of S calls omitted. These five contexts perturb
   the score while keeping eligibility and the peak timeline fixed.
4. **Distributionally robust calibration.** The empirical risk is the
   occurrence of a switch on a scored non-N event. For arbitrary mixtures
   of calibration patients, the largest patient risk determines the worst
   case. The [calibrator](../../scripts/hvr_calibrate.py) uses each patient's
   maximum upper score across eligible non-N calls at either tolerance,
   including unmatched calls inside reference coverage. Round the largest
   upward to a thousandth and add 0.003, subject to a 0.05 minimum. Act
   only if the lowest score across contexts exceeds the cutoff. Of 20
   eligible calibration patients, 12 contributed scored non-N examples.
   The [frozen cutoff](results/hvr-frozen.json) is 0.070. Omitting p05995
   lowers it to 0.069. Other single omissions have no effect. These
   empirical bounds do not cover unseen patient distributions or give
   calibrated probabilities.

The primary rule excludes unscored calls from the calibration loss and
reports their changes separately. It never reads reference coverage at
inference. The sensitivity analysis treats all unscored calibration calls
as adverse, raising the limit to 0.132. It still cannot exclude unscored
switches in other patients.

| Development rule | Total switches | Confirmed N | Unscored |
| --- | ---: | ---: | ---: |
| Full context only | 441 | 399 | 42 |
| All five contexts, primary | 431 | 389 | 42 |
| Primary plus 0.010 | 397 | 361 | 36 |
| Adverse unscored calibration | 42 | 35 | 7 |

## New patient protocol

Commit `51e0d69` froze scoring, calibration and selection before new
patient scoring. The [manifest](../../configs/hvr.json) uses the s00
segment and excludes prior patient IDs and duplicate waveform hashes.
Of 8,071 unused candidates, require at least 100 reference N. In blocks
of 30 reference RR intervals, count short incoming intervals at N
between 40% and 80% of the median when relative median absolute deviation
is at least 0.12. Take the highest counts in 72 mixed N/S and 64
S-negative records, then 24 remaining mixed records by S count, breaking
ties by ID. Reference labels serve sampling and assessment only. Keep
the existing recovery criterion of fewer than ten original detector
peaks per minute. This is an enriched challenge and estimates apply to
the selected segments.

## Independent results

Of 160 patients screened, 34 qualified. Eleven had both N and S
and 23 had no reference S. Four patients contributed 376 eligible
calls. Three received automatic corrections, all in the S-negative
group. Of 364 switches, 360 matched N and four were unscored at both
tolerances. No scored switch matched S, V, F or an unmatched peak.

| Patient | False S before | False S after | Confirmed N | Unscored switches |
| --- | ---: | ---: | ---: | ---: |
| p03991 | 290 | 12 | 278 | 2 |
| p00963 | 63 | 13 | 50 | 1 |
| p04618 | 65 | 33 | 32 | 1 |
| All remaining patients | 29 | 29 | 0 | 0 |
| Total | 447 | 87 | 360 | 4 |

Pooled S precision increased from 137/584 (23.46%) to 137/224
(61.16%). Correct N increased from 2,704 to 3,064 of 155,322.
S recall was unchanged at 137/1,065 (12.86%) and V at 38/2,177
(1.75%). The very low absolute recalls describe this sparse-detector
challenge. No reference F was present. Full-context scoring gave the
same result. The additional 0.010 margin retained 337 confirmed
corrections. The adverse unscored cutoff produced no changes.

**Limits of transfer.** p03991 accounted for 77.22% of confirmed
corrections. Removing that patient leaves 82. The paired patient
bootstrap 95% interval for the precision gain included zero
(0.00 to 52.93 percentage points across 10,000 resamples). The
11 mixed records retained all 23 false S. Among them, p02293
had 12 eligible calls but no changes. This screen shows fewer
false alarms in some S-negative segments. It leaves the effect of
automatic switching in mixed N/S patients untested. Future validation
should enrich for mixed records with locally irregular episodes
and retain separate S-negative controls.

## Audit and reproduction

See the [complete matrices](results/hvr-results.json),
[patient counts](results/hvr-patients.csv), [switches with evidence](results/hvr-events.csv)
and [independent rematching](results/hvr-audit.csv). Columns for unscored
calls cover Q and unmatched calls outside reference coverage. Unmatched
calls within coverage are reported separately. The audit rematches both
timelines on every patient with eligible development calls and every
qualifying new patient. It also reconstructs the calibration from the
score and reference arrays. The JSON keys 36 and 54 denote sample
tolerances at 360 Hz.

Rebuild [prior study caches](adaptive_expansion.md) first. Use an unused
output path for single-lead CSV review. No reference annotations are
supplied to the review command.

```sh
uv run --locked python -m scripts.hvr_calibrate
uv run --locked python -m scripts.hvr_report --development
uv run --locked --group deep python -m scripts.hvr_data
uv run --locked python -m scripts.hvr_report
uv run --locked python -m scripts.hvr_audit
uv run --locked --group deep python -m scripts.hvr_replay
uv run --locked python -m pytest -q tests/test_hvr.py
uv run --locked --group deep python -m scripts.hvr_review lead.csv --lead ECG --fs 250 --patient icentia-p10915 --output audit.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
