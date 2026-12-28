# Multiscale ECG Transformer for residual S errors

**The experimental automatic rule reduced S beats called V in SVDB 852
from 64 to 60.** These are the four beats previously flagged for
[exploratory review](encoder_lopo.md). The classifier and calibration
excluded 852, but the decision rule used historical outcomes including
852. This is a retrospective result. The guarded rule made **zero changes**
in the 374 windows scored after the guard was fixed. Evidence for
automatic recovery in new patients remains insufficient. The production
model and its default output are unchanged.

## Decisions and evidence

All comparisons use the existing peaks, exclusions and domain graph
decisions. The previous locked LOPO classifier made no automatic changes.
This layer can only move retained V predictions to S. In 852, 57 of the
64 errors reached the 88-candidate input. Seven fell outside this grid.
Both 100 and 150 ms one-to-one matching gave the same four corrections.
The table reports 100 ms results.

| Metric in 852 | Previous automatic | Guarded automatic |
| --- | ---: | ---: |
| S called V | 64 | 60 |
| S precision | 81.63% | 81.93% |
| S recall | 62.31% | 63.55% |
| S F1 | 70.67% | 71.58% |
| V precision | 7.56% | 7.83% |
| True V retained | 9/9 | 9/9 |

N decisions were identical. The record has no reference F, so F recall
is undefined there. Across 1,244 windows the guarded rule corrected 20 S,
including 13 in fitting patients. It changed no other outcomes and made
no changes outside annotation coverage. There were zero patient and
window regressions at either tolerance for N, S and F precision, recall
and F1 or V true positives. A lack of changes supplies little information
about risk when the rule actually fires.

## Which results were independent

The [model archive](results/mst-frozen.json) in commit `85daeb6` fixes
the nine trained models, scaling, patient partitions and calibration.
We used the project identity mappings for European ST-T, INCART and
LTSTDB, grouping repeated windows. Some record IDs serve as patient
proxies. Prior feature extractors and earlier research have used these
databases. Patient exclusion below applies to this training and calibration.

| Partition | Windows | Groups | Groups with candidates | Candidates | Reference S among candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weight fitting | 319 | 95 | 58 | 9,375 | 932 |
| Calibration | 141 | 43 | 31 | 5,677 | 306 |
| SVDB 852 | 1 | 1 | 1 | 88 | 57 |
| Historical outside fitting, calibration and 852 | 683 | 258 | 65 | 12,893 | 521 |
| Additional time intervals in returning groups | 100 | 89 | 8 | 967 | 11 |

The initial policy made one false S from N in 852 and lost two V in
Long-Term AF 121. We inspected the target and the historical test and
long splits, then added a [morphology guard](../../src/mst_guard.py).
The revised rule recovered one S each in Long-Term AF 06, 101 and 121.
This reduced S called V from 1,038 to 1,035 across the 258 historical
groups. All 51,045 previously correct V at 100 ms remained correct.
No S was recovered in the 18 other SVDB test groups or in LTSTDB.
The three historical recoveries are exploratory.

Commit `f3f338b` fixed the guard and [additional sample](../../configs/mst-additional.json)
before scoring 258 existing LTSTDB windows, 16 NSRDB windows and the
100 additional windows. The first 274 overlap the historical table.
These 374 windows contained 1,468 candidates with 167 S and 241 total
S called V. The rule abstained throughout. These windows were held back
from guard revision in this experiment. Prior studies used the historical
ones. A fourth LTSTDB sample could not be fetched because the signal
range request returned HTTP 403.

The 100 additional windows span 55 hours in 89 returning groups.
For each of 90 European ST-T records we skipped the initial half hour.
For seven Long-Term ECG and three Long-Term AF records we skipped the
first six hours. Within the remaining complete half hours or hours,
respectively, we selected the interval with the most S references,
breaking ties by earliest start. This enriches the sample. Labels
determine interval selection and evaluation only.

## Model and calibration

Each two-lead beat has three views of 96 samples. The wide view takes
every other point from offsets −104 to +86 on the 360 Hz grid. The
pre-QRS view covers −104 through −9. The rhythm view averages groups
of eight samples in a centered 768-point window. The model embeds four
patches per view, a token for 86 context and morphology features, and a
classification token. Two pre-normalized Transformer blocks use width
24, three heads and feed-forward width 48. Inference uses the full
recording, including later beats, so it is offline.

Each variant used seeds 31, 61 and 97, 320 AdamW steps and batches of
96. Sampling balanced patients within S, V and other outcomes at masses
0.5, 0.3 and 0.2. The loss combines smoothed three-way cross entropy
with 0.15 times supervised contrastive loss at temperature 0.15.
Within-patient pairs are excluded from both the positive set and the
denominator. Inputs include no patient or dataset identifier.

For each beat we subtract the across-seed standard deviation from
the mean S-versus-rest log odds. Logistic calibration gives equal total
weight to each calibration group with candidates. The full model uses
slope 0.38385 and intercept −0.72331. The high threshold is the larger
of 0.70 and the highest negative calibration probability rounded up to
a hundredth. This cutoff applies only to the high-confidence route.
The guard requires supporting S timing and shape there. A second route
uses rhythm and S/V distance separation above 0.50. The distinctive
match route uses a majority of seed votes and a score above 0.10,
close to the fitting fraction of S. This last floor was relaxed from
0.15056 after inspection. All four 852 changes used that route with
scores from 0.121 to 0.351. The distinctive pattern had no fitting or
calibration examples. These low scores warrant independent replication.

| Rule | 852 correct / wrong | 258 historical groups correct / wrong | True V lost in those groups |
| --- | ---: | ---: | ---: |
| Initial policy | 3 / 1 | 4 / 3 | 2 |
| Calibrated high threshold alone | 0 / 1 | 1 / 1 | 0 |
| Guard with raw scores and same cutoffs | 3 / 1 | 56 / 87 | 79 |
| Guarded single scale | 1 / 0 | 0 / 0 | 0 |
| Guarded multiscale without contrastive loss | 3 / 0 | 1 / 0 | 0 |
| Guarded multiscale with contrastive loss | 4 / 0 | 3 / 0 | 0 |

Each trained variant has its own calibrator. The raw comparison tests
removal of calibration without retuning the thresholds. The 852 changes
depend on an existing morphology hypothesis and cannot be attributed
to the Transformer alone.

## Confidence on patients outside model fitting

We measured binary S versus all remaining outcomes, including unmatched
candidates, at 100 ms. We averaged losses within each group and then
across groups with candidates. The [paired bootstrap](results/mst-uncertainty.json)
uses 10,000 resamples of whole groups, with seed 61. Intervals describe
calibrated minus raw log loss for these fixed scores.

| Group | Raw log loss | Calibrated | 95% interval for difference | Raw Brier | Calibrated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibration | 0.468 | 0.355 | In sample | 0.133 | 0.109 |
| Historical 65 with candidates | 0.316 | 0.262 | −0.108 to −0.005 | 0.091 | 0.075 |
| LTSTDB only | 0.256 | 0.277 | −0.027 to 0.061 | 0.072 | 0.081 |
| Additional time intervals | 0.359 | 0.325 | −0.176 to 0.050 | 0.106 | 0.099 |
| All windows scored after guard revision | 0.286 | 0.291 | −0.050 to 0.046 | 0.082 | 0.086 |

Only 26 of 65 historical groups improved in log loss. The overall
mean hides deterioration in LTSTDB and does not establish uniform
calibration. A useful next test would prospectively lock all routes
and evaluate previously unused patients with S/V confusions, including
cases with distinctive matches, before considering deployment.

## Reproduction

Start with the [encoder study caches](encoder_lopo.md#reproduction).
Keep signals, candidate arrays and CSVs local. Regenerate in a scratch
checkout. The [record counts](results/mst-records.json) reproduce the
[grouped report](results/mst-summary.json) without the ECG files.

```sh
uv run --locked python -m scripts.mst_cache fit calibrate target test long nsr ltstdb ltstdb_next ltstdb_third
uv run --locked --group deep python -m scripts.mst_train
uv run --locked --group deep python -m scripts.mst_freeze
uv run --locked --group deep python -m scripts.mst_additional
uv run --locked --group deep python -m scripts.mst_report
uv run --locked python -m scripts.mst_uncertainty
uv run --locked --group deep python -m pytest -q tests/test_mst.py
uv run --locked --group deep python -m scripts.mst_review signal.csv --leads ECG1 ECG2 --fs 128 --output audit.csv
```

Use the input's actual sampling rate and lead names. The research CSV
records peak position at 360 Hz, prior decision, calibrated S score,
log-odds dispersion, route and final decision. We checked all 2,670
positions and decisions and all 88 scores and dispersions against
cached inference for 852. All four changed peaks matched the prior
exploratory flags exactly.
