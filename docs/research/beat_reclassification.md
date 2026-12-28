# Reclassifying V calls with patient-specific normal templates

**Decision.** Keep the new rule optional for offline research. On Long-Term AF
minutes 150–180 it corrected ten N beats in three of 56 recordings and
retained all 1,391 correct V calls. It did not recover any of the 50 S
beats called V in that window. In the first half-hour of European ST-T
it corrected 69 N beats in five of 79 patients. The gain is concentrated
and the evidence for recovering S on new data remains limited.

## Confirmation and controls

The comparator is the [protected two-lead QRS validator](qrs_validation.md).
Both policies use exactly the same peaks. Each correction below moves
a predicted V to its true class. No other decisions changed.

| Cohort | False V before → after | N recovered | S recovered | V precision before → after | V recall, unchanged |
|---|---:|---:|---:|---:|---:|
| Long-Term AF, 150–180 min, temporal confirmation | 1,820 → 1,810 | 10 | 0 | 43.32% → 43.46% | 72.79% |
| European ST-T, 0–30 min, cross-database control | 758 → 689 | 69 | 0 | 60.68% → 62.94% | 94.51% |
| Long-Term AF, 120–150 min, retrospective | 2,134 → 2,124 | 8 | 2 | 37.25% → 37.36% | 73.36% |
| Long-Term AF, 90–120 min, retrospective | 2,575 → 2,460 | 104 | 11 | 27.85% → 28.78% | 73.36% |

- In temporal confirmation, false V fell by 0.55%. The paired 95%
  bootstrap interval was 0–1.25%. V F1 rose from 54.31% to 54.42%.
  N errors called V fell from 1,471 to 1,461. All 299 additional
  V peaks remained. This comparison uses later data from the same
  people and cannot establish generalization to new patients.
- European ST-T contributed 90 recordings. We combined linked records
  before resampling the 79 patients. False V fell by 9.10% (95% interval
  2.04–23.12%). The largest contributor accounted for 34 of 69
  corrections. V F1 rose from 73.91% to 75.56%, retaining 1,170 of
  1,238 V references. These records were separate from development of
  this reclassification rule. Earlier project studies have used them.
- No AF window contained confirmed F. Of 50 European ST-T F references
  the comparator detected zero correctly, and that count remained zero.
  The historical MIT-BIH and SVDB controls retained 108 of 387 and zero
  of 23 correct F calls respectively. Unchanged F does not imply good F
  detection.
- At minutes 90–120 the earlier benchmark contained 2,317 N and 170 S
  called V. The revised counts are 2,213 and 159. Record 104 accounts
  for 105 of 115 corrections. Ten remain outside this record.

## Selection and failure analysis

1. Commit `267c809` fixed the initial routes. Threshold selection used
   16 development AF identifiers, 28 additional AF identifiers through
   minute 90, 21 MIT-BIH strict DS2 records and 78 SVDB records.
   MIT-BIH and SVDB are calibration controls here. We excluded another
   28 AF identifiers from this selection. The upstream peak pipeline
   had already seen historical data from those identifiers.
2. On those 28 identifiers over minutes 0–120 the initial rule made
   289 changes. It retained every true V but moved 18 S to N and three
   N to S. Four patients had a protected metric decline. This failed
   the acceptance criterion despite 12 correct changes and no mistakes
   in the original 120–150 minute temporal test.
3. Commit `5cdcacb` added rhythm checks before evaluating minutes
   150–180. In retrospective replay of the 28 identifiers the revised
   rule retained 141 correct N and 17 correct S changes with zero
   incorrect changes. Six identifiers benefited. The original held
   group now belongs to development for this revised rule.
4. Across all 513 record windows, including calibration and repeated
   patients, the revised rule corrected 259 N and 43 S calls while
   preserving all 19,829 correct V decisions. These are audit totals.
   The 513 windows are not independent samples. SVDB contributed 23 N
   and 24 S corrections. Removing waveform error and template spread
   checks while retaining the timing and anchor requirements lost
   92 correct V calls in 14 records in the final AF window.

## Decision rule

Use the original predictions and both synchronized leads. Only consider
retained V calls. Require agreement of the peak detectors, adjacent RR
intervals longer than 85 samples at 360 Hz and low square-wave scores.
Take up to 16 qualifying N anchors on either side within 90 seconds,
requiring at least 12 total and both sides represented. The method
uses future beats and cannot operate causally. No reference annotation
or revised label enters the template.

Center the two filtered waveforms around each R peak and compute the
pointwise median on each lead. Over a shared shift of up to six samples,
minimize the worst-lead relative waveform error plus half the worst-lead
relative first-difference error. Reject dispersed templates. Measure
coupling and pause relative to local median RR. Use up to 50 nearby
calls per side to count N and S votes with similar timing.

Each of three routes searched 19 cutoffs from 0 to 0.90. Require
zero incorrect changes on calibration even after expanding the cutoff
by 10%. Maximize records helped, then correct calls, then prefer the
smaller cutoff. A zero limit disables a route. The limits were 0.50
for normally timed N, 0.45 for irregular N and 0.60 for premature S.
This is an empirical recall constraint with no population guarantee.

The added [rhythm safeguards](../../src/beat_protection.py) require a
preceding interval of at least 80% of local RR, a following interval
at most 130% and local N prevalence at least 50% for N. A preceding
interval shorter than 450 ms also requires a stable rhythm and at
least five N votes. S needs at least two S votes, increasing to three
after a long pause. Insufficient evidence leaves the original call intact.

## Audit and reproduction

Match references one-to-one at 100 ms. Keep all matched beats and missed
references. Count an unmatched call only if bracketed by references at
most two seconds apart. Q is alignment-only. A repeat at 150 ms
confirmed the same corrections with no decrease in per-record V recall
or N, S and F precision, recall or F1. Intervals use 10,000 paired
bootstrap draws. The archive stores baseline matrices and moves from
V into N and S by reference row. The time keys 36 and 54 are samples
at 360 Hz. See the [frozen search](results/br-frozen.json),
[summary](results/br-summary.json) and [record audit](results/br-records.json).

Start with the [QRS cache](qrs_validation.md#reproduce-the-study) and
the local European ST-T files in [the manifest](../../configs/edb.json).
Use the original channel order. The new
[150-minute](../../configs/br-later.json) and
[180-minute](../../configs/br-check.json) manifests verify extended
[Long-Term AF](https://physionet.org/content/ltafdb/1.0.0/) prefixes.
The [European ST-T](https://physionet.org/content/edb/1.0.0/) run
checks the local files before processing. Raw signals stay local.

```sh
uv run --locked --group deep python -m scripts.qv_temporal --later
uv run --locked python -m scripts.qv_cache --later
uv run --locked python -m scripts.br_cache calibration separate temporal future
uv run --locked --group deep python -m scripts.qv_temporal --check
uv run --locked python -m scripts.qv_cache --check
uv run --locked python -m scripts.br_check
uv run --locked --group deep python -m scripts.br_european
uv run --locked python -m scripts.br_report
uv run --locked python -m pytest -q tests/test_beat_reclassification.py
```

To reproduce the initial selection separately, run `scripts.br_freeze`
as a module after preparing calibration data. The optional CSV audit
accepts a two-lead signal in mV and preserves the earlier columns.

```sh
uv run --locked --group deep python -m scripts.pv_review signal.csv --leads ECG1 ECG2 --fs 128 --beat-audit --output audit.csv
```

The appended columns give anchor count, shape and slope errors,
timing votes and `beat_decision`. The output matched the cached replay
for all 2,496 detections of record 104 at minutes 90–120. The deployed
pipeline and the default CSV output are unchanged.
