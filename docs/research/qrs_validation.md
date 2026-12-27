# Adaptive QRS validation in annotated intervals

**Decision.** Keep the protected validator available for offline audit.
In the final half-hour it removed 12 of 100 additional V detections
between closely spaced reference beats. The number of false V calls
fell from 2,587 to 2,575 (0.46%). All 994 correct V calls remained,
with unchanged N, S and F outputs and no new missed beats. The main
remaining problem is classification of actual beats. There were 2,317
N and 170 S references called V. The validator cannot repair those
class errors. The deployed detector and classifier are unchanged.

## Temporal confirmation

Compare with the [adaptive two-lead artifact filter](peak_validation.md).
From each of 56 LTAFDB identifiers we extracted two further half-hours.
We ran the existing classifier independently on each block. The same
records contributed earlier data to threshold selection. These later
segments test a time shift on previously seen people. They do not
establish performance on unseen patients.

| Minutes and policy | False V | Unmatched V | V precision | V recall | V F1 | New missed beats |
|---|---:|---:|---:|---:|---:|---:|
| 60–90, adaptive | 2,867 | 655 | 29.05% | 81.41% | 42.82% | 0 |
| 60–90, protected, retrospective | 2,588 | 376 | 31.21% | 81.41% | 45.12% | 0 |
| 90–120, adaptive | 2,587 | 100 | 27.76% | 73.36% | 40.28% | 0 |
| 90–120, protected, confirmation | 2,575 | 88 | 27.85% | 73.36% | 40.37% | 0 |

In the confirmation block five recordings benefited. The largest
contributed five of the twelve exclusions. Seven remained when it was
left out. A 10,000-draw paired bootstrap over 56 records gave a
percentile 95% interval of 0.06–1.47% for the relative reduction in
false V. The earlier exploratory burst gate removed zero in this
block. At minutes 60–90 the protected variant removed 279, including
251 on record 114. The burst gate removed 248 on that one record.
Do not pool repeated windows as independent observations.

**Counting rule.** References are matched one-to-one within 36 samples
(100 ms at 360 Hz). Keep all matched beats and missed references.
For the primary annotated view count an unmatched detection only
between consecutive reference beats at most two seconds apart.
This excludes long gaps and unannotated lead-ins. Q participates in
alignment and stays excluded from class metrics. Reference timestamps
and labels never enter the validator. All exclusions are re-matched
and every retained match is checked. The archive also includes the
entire timeline and the earlier view within two seconds of any reference.
A [sensitivity analysis](results/qv-sensitivity.json) repeating
one-to-one matching within 150 ms found the same decrease of twelve
in the final window and no new misses or V recall losses in any cohort.

There are no reference F beats in the AF windows. For F we checked
the earlier MIT-BIH and SVDB comparisons with 387 and 23 reference F,
respectively. The original correct F counts remain 108 and zero.
Preservation of F on AF with confirmed fusion beats remains untested.

## Selection and failure analysis

1. Keep the primary peak grid, all previous adaptive exclusions and
   the original RR features. Use two synchronized leads. Only consider
   remaining V calls more than 200 ms from both neighbouring detections.
   A candidate must lack direct corroboration from a secondary peak
   but have a secondary quality score of at least 0.28.
2. Build an adaptive bank from nearby peaks with detector agreement,
   adequate contrast on both leads and low square-wave scores. Use
   up to 25 neighbours within 60 seconds on either side. Exclude the
   candidate itself, require at least eight anchors and preserve the
   original decision if there is insufficient support. Align the two
   leads to their respective detected centers. Compute median templates
   and recurrent morphology correlations on filtered QRS windows
   allowing shifts of up to six samples.
3. Estimate the signed lead delay and its median absolute deviation
   from the anchors. Evaluate the secondary waveform at the expected
   center. Require at least 72% of anchor offsets within 12 samples
   of the local median. Large timing disagreement, low normalized
   QRS energy and weak secondary or paired template support can
   justify exclusion when the prior noise score is high. A separate
   path handles sustained, weak secondary deflections flanked by
   synchronized beats. The algorithm is offline and uses future
   neighbours.
4. Commit `55356f2` fixed a grid of 120 combinations on the historical
   records, including the earlier controls. Of these, 48 excluded
   no matched references. Prioritize records helped, then gains
   outside the largest contributor, then total annotated gains.
   The selected noise floor, support limit and secondary energy
   limit were 0.90, 0.90 and 0.60.
5. The initial combined rule excluded 294 unmatched V at minutes
   60–90 and one matched N that had been called V on record 56.
   Counting that beat as a miss violated the safety criterion.
   Commit `7dbc18e` added protection for recurrent primary morphology
   with at least 80% of local QRS energy, and increased the timing
   margin by 50 ms. This correction was fixed before scoring minutes
   90–120. The original combined rule removed 33 unmatched V there
   without a new miss. The protected variant is more conservative.
   Switching back on the basis of that result would reuse confirmation
   data. Removing the isolated template checks cost one matched N in
   confirmation. Removing the isolated delay checks cost one matched
   N in the first temporal block. The sustained path is shared.

## Historical recalculation

These are selection records, reported for reproducibility. The
protected rule excluded no matched beat in any replay and retained
all N, S and F decisions. The reduction in the replication cohort
was highly concentrated. Only three of its 2,681 exclusions were
outside the largest contributor.

| Source | Annotated false V before | After | Records helped |
|---|---:|---:|---:|
| Development AF | 890 | 880 | 2 |
| AF first 30 minutes | 1,389 | 1,375 | 3 |
| AF following 30 minutes | 521 | 514 | 4 |
| AF replication | 6,933 | 4,252 | 4 |
| MIT-BIH strict DS2 | 168 | 168 | 0 |
| SVDB | 1,505 | 1,499 | 3 |

## Reproduce the study

[Thresholds and split](results/qv-frozen.json) · [Results and ablations](results/qv-summary.json)
· [Record-level audit](results/qv-records.json) · [90-minute hashes](../../configs/qv-temporal.json)
· [120-minute hashes](../../configs/qv-confirm.json)

The source is the [PhysioNet Long Term AF Database](https://physionet.org/content/ltafdb/1.0.0/).
Follow the [earlier cache instructions](peak_validation.md#reproduction-and-audit)
first. New downloads extend verified prefixes. Signals and per-peak
features stay local. The confirmation command checks the previous
prefix, and the 90-minute command checks the original hour. Use a
separate checkout for regenerating results.

```sh
uv run --locked --group deep python -m scripts.qv_temporal
uv run --locked python -m scripts.qv_cache
uv run --locked python -m scripts.qv_cache --temporal
uv run --locked --group deep python -m scripts.qv_temporal --confirmation
uv run --locked python -m scripts.qv_cache --confirmation
uv run --locked python -m scripts.qv_report
uv run --locked python -m scripts.qv_sensitivity
uv run --locked python -m pytest -q tests/test_qrs_validation.py
```

The optional `scripts.qv_freeze` command rebuilds the historical
threshold search. Per-record matrices retain the prior row and column
order. The removed vector counts additional exclusions by reference
class across the entire block. The unmatched reduction is view-specific.

For an offline two-lead CSV in mV choose a new output file.

```sh
uv run --locked --group deep python -m scripts.pv_review signal.csv --leads ECG1 ECG2 --fs 128 --qrs-audit --output audit.csv
```

The existing keep and validated columns preserve the previous method.
The optional columns include anchor count, expected delay and timing
residual in 360 Hz samples, template correlations, noise score and the
protected `qrs_keep` and `qrs_decision`. Missing evidence stays blank.
Record 56 CSV replays reproduced all 7,009 decisions in both blocks,
including retention of the previously missed beat.
