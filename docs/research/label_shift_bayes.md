# Patient-specific label shift and prototype verification

The three experimental V-to-S changes in SVDB 852 agree with the
published beat annotations. The cost model still prefers V. The
automatic research rule made five correct changes in the historical
held cohort and none on fresh records. Production stays unchanged.

## SVDB 852

The [native audit](results/lsb-852.json) verifies the source checksums
and finds one S annotation within 100 ms of each detection. The table
uses zero-based sample positions. S scores come from the frozen
[diagnostic replay](results/lsb-diagnostics.json).

| Peak at 360 Hz | Native detection / reference at 128 Hz | Previous S | Shift only | Updated S | Updated V | Estimated saving |
|---:|---:|---:|---:|---:|---:|---:|
| 52,562 | 18,689 / 18,690 | .139 | .192 | .436 | .489 | −1.60 |
| 130,276 | 46,320 / 46,321 | .092 | .128 | .401 | .544 | −1.84 |
| 225,967 | 80,344 / 80,344 | .115 | .118 | .398 | .551 | −1.86 |

The mean predicted cost disadvantage fell from 3.14 to 1.77 units.
All three decisions remain conflicts. The native audit excludes all
three queries together, aligns both leads with a common lag of up to
four samples and compares the median similarity of the five closest
examples in each predicted class. Both leads favour predicted V over
predicted S for all three queries in both the short and wide windows.
Predictions used as prototypes can themselves be wrong.

The automatic result remains **36 S called V**. A separate replay
applies only the three reference-confirmed changes, leaving **33**
and raising S recall from 71.03% to 71.96% at 100 ms. This uses
existing annotations on a repeatedly examined record. It provides
neither independent clinical adjudication nor evidence of automatic
generalization.

## Protocol

* Commit `857a12c` reserved all 25 remaining MGH/MF records with an
  S-group beat and eight V controls among 99 records. Selection used
  reference counts. The 25 S-bearing records contained 30 S beats.
  The original lead selector recognized 32 records. The remaining
  header, mgh070, uses bare I, II and V names. A [supplemental
  replay](results/lsb-supplement.json) uses II and I separately.
* Commit `c2ca782` fixed the model before scoring the new cohorts.
  The [split and source hashes](results/lsb-frozen.json) preserve
  114 fit, 52 calibration and 49 risk groups. The historical held
  cohort was used in earlier experiments and inspected during
  development. The ST Change check includes all 18 two-channel
  recordings from earlier F controls. MGH/MF record IDs serve as
  patient proxies. Distinct file hashes cannot prove distinct people.
* Estimate six source proportions on residual V candidates in fit
  and calibration, capping each patient's total weight at 128. For
  each recording window, hold out every third candidate in turn.
  On the other two folds run 20 soft label-shift iterations with
  32 prior counts, a cap of 128 effective observations and prevalence
  ratios clipped to [0.25, 4]. This assumes stable class-conditional
  evidence. Recordings with different noise or labels can violate it.
* Update S vs V with a Beta prior of strength 16 centred on the
  shifted conditional odds. Other beats with similar RR pairs
  supply at most 12 effective predicted S/V votes. The update
  preserves the remaining four probabilities. Votes are correlated
  pseudo-observations. This offline analysis uses both past and future
  context. The patient state resets at each window.
* Require positive expected savings under the [previous costs](class_conditional_memory.md),
  relative coupling below 0.8, normalized RR sum below 2, local density
  above 0.2 and similarity of at least 0.25 to an earlier provisional S
  anchor. Require the average top-three S distance to beat both N and
  V in at least three of four views. This is equivalent to retaining
  a positive median log margin after deleting any single view.
  Each comparison excludes its own query. The frozen rule made eight
  correct development changes, all in calibration, with no changes
  in the risk split. The risk split gives no precision estimate.

## Paired outcomes

Counts use the previous guarded policy as baseline and 100 ms matching.
The same five held corrections and three reference-assisted changes
survive 150 ms matching. The [archive](results/lsb-records.json)
stores paired movements for both tolerances. The
[summary](results/lsb-summary.json) includes cohort and class metrics.

| Cohort | Groups | S called V before → after | Correct automatic changes | Wrong |
|---|---:|---:|---:|---:|
| Historical held | 222 | 435 → 430 | 5 | 0 |
| LTSTDB within held | 80 | 131 → 126 | 5 | 0 |
| SVDB 852 separately | 1 | 36 → 36 | 0 | 0 |
| MGH/MF development | 37 | 665 → 661 | 4 | 0 |
| MGH/MF samples 2–4 | 108 | 528 → 528 | 0 | 0 |
| MGH/MF sample 5 | 32 | 7 → 7 | 0 | 0 |
| Additional mgh070 | 1 | 1 → 1 | 0 | 0 |
| ST Change controls | 18 | 32 → 32 | 0 | 0 |

Four held corrections came from s3077 and one from s3073. Holding
the prototype gate fixed, the static and shift-only variants each
recovered seven held errors with zero wrong changes. The full update
lost two of those gains by count. The stricter variant recovered one.
The full rule preserved observed N and F metrics and V recall in
every evaluated group. Zero actions on the fresh cohorts leave
precision of additional corrections undefined.

Of seven fresh primary errors, six reached the candidate grid. All
six failed the cost, prototype and anchor checks. ST Change had 31
eligible errors and all lacked both prototype agreement and a matching
anchor. Removing all checks except positive saving would recover one
ST Change beat, misclassify six N beats on fresh MGH/MF, and cause
147 wrong changes on historical held data, including 82 V beats.

| Mean per-patient S Brier on residual candidates | Prior | Shift only | Full update |
|---|---:|---:|---:|
| SVDB 852 | .45202 | .45443 | .32770 |
| Historical held | .03767 | .03995 | .04014 |
| MGH/MF sample 5 | .03030 | .02839 | .03131 |
| ST Change | .04887 | .04719 | .05296 |

Lower Brier is better. The full update improves 852 but worsens
average probability accuracy on the three other rows. Keep this
experiment offline. The next test should compare a static gate with
reliability-weighted RR evidence on a separately reserved cohort with
confirmed S-to-V errors and independent prototype labels.

## Reproduction

Start from the [prior caches](class_conditional_memory.md). Keep
signals, local caches and per-beat exports outside version control.

```sh
uv run --locked python -m scripts.lsb_cache
uv run --locked python -m scripts.lsb_train
uv run --locked --group deep python -m scripts.lsb_mgh
uv run --locked --group deep python -m scripts.lsb_stdb
uv run --locked python -m scripts.lsb_report
uv run --locked python -m scripts.lsb_verify
uv run --locked python -m scripts.lsb_diagnostics
uv run --locked --group deep python -m scripts.lsb_supplement
uv run --locked python -m pytest -q tests/test_lsb.py
uv run --locked --group deep python -m scripts.lsb_review signal.csv --leads A B --fs 128 --patient svdb-852 --output audit.csv
```

The audit takes two lead columns, the actual sampling frequency and
a canonical group ID. It exports research decisions without reference
labels. Direct replay matched 2,670 positions and all 80 previous
candidate S scores in 852.

Data sources include PhysioNet's [Supraventricular Arrhythmia Database](https://physionet.org/content/svdb/1.0.0/),
[MGH/MF Waveform Database](https://physionet.org/content/mghdb/1.0.0/)
and [MIT-BIH ST Change Database](https://physionet.org/content/stdb/1.0.0/).
See each database for attribution and licensing.
