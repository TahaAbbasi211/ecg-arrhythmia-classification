# Patient-invariant metric learning and temporal voting

**LTSTDB had 31 correct automatic changes from V to S on patient-held-out
predictions.** Thirty came from group s3077 and one from s2050.
The previous [morphology and risk study](morphology_risk.md) left 199
S beats called V across LTSTDB. The new layer left 168. Its first
frozen rule already achieved these 31 corrections. A subsequent revision
reduced the errors in SVDB 852 from 53 to 50. That second finding is
retrospective. The production classifier and default CSV are unchanged.

## Paired decisions at 100 ms

| Metric | LTSTDB before | LTSTDB after | 852 before | 852 after |
| --- | ---: | ---: | ---: | ---: |
| S called V | 199 | 168 | 53 | 50 |
| S precision | 88.16% | 88.25% | 82.42% | 82.63% |
| S recall | 37.60% | 37.93% | 65.73% | 66.67% |
| S F1 | 52.71% | 53.06% | 73.14% | 73.79% |
| V precision | 71.95% | 72.72% | 8.33% | 8.57% |
| Correct V | 2,098 | 2,098 | 9 | 9 |

The layer can only move retained V predictions to S on the previous
peak grid. In 852, 46 of the remaining 53 errors reached the 77
candidates. The three changes were at samples 586164, 591987 and
632982 on the 360 Hz grid. Both 100 and 150 ms one-to-one matching
confirmed all 34 revised changes across 1,448 windows and 401 groups.
N and F calls were identical, and no V was lost. No patient or window
lost N, S or F precision, recall or F1. No change was outside annotation
coverage. F recall is undefined in 852 because it has no reference F.

| Evaluation subset | Windows | Groups with candidates / total | Candidates | Reference S among candidates | Correct / wrong changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| LTSTDB | 258 | 19 / 80 | 500 | 155 | 31 / 0 |
| LTSTDB excluding s3077 | 255 | 18 / 79 | 359 | 18 | 1 / 0 |
| Other SVDB test groups | 18 | 11 / 18 | 1,269 | 77 | 0 / 0 |
| Historical held-out groups | 691 | 49 / 222 | 5,748 | 282 | 31 / 0 |
| Additional time intervals | 100 | 6 / 89 | 691 | 0 | 0 / 0 |

Subsets overlap. The 222 groups exclude 852, metric training, global
score fitting and the fixed SVDB and European ST-T risk sets. LTSTDB
contributes out-of-fold predictions. Only 156 of these groups are in
domains with an automatic rule. Unsupported sources always pass through.
Across those 156 groups the count of S called V fell from 349 to 318.
The remaining 18 SVDB test groups stayed at 91. Removing s3077 from
the evaluation leaves one recovery, from 60 errors to 59. This
sensitivity analysis keeps all fitted models fixed.

We also [refitted all four LTSTDB folds without s3077](results/piv-sensitivity.json).
The excluded patient contributed to neither score fitting nor risk
calibration nor evaluation in this check. On the other 79 groups,
18 had candidates. Log loss fell from 0.2738 to 0.2318 and ECE fell
from 0.0957 to 0.0731. The single correction in s2050 persisted. This
shows how much more concentrated the automatic gains were than the
improvements in average calibration.

## Patient separation and the metric

Commit `3369d6d` specified the algorithm. Commit `d247cb9` saved the
[projections, calibration coefficients and risk partitions](results/piv-frozen.json)
before the new model's initial replay. The project already used these
databases. The patient split applies to this new layer. Prior stages
include rules designed after historical inspection. Earlier development
used 852. We group repeated windows using the project's identity maps,
with record IDs serving as proxies when necessary.

The metric uses 9,360 candidates from 58 of 95 fitting groups. A
two-dimensional Fisher projection separates S, V and all other outcomes
including unmatched detections. Each class gives equal weight to its
contributing patients. Within-class covariance includes a penalty of
three times the dispersion of patient means and a diagonal ridge of
0.35. This discourages patient identity effects. It cannot establish
complete invariance. Two signed distance differences compare S to the
other and V centers.

The global logistic score combines these margins with the previous
log odds and temporal evidence. It used 12,764 candidates from 36 of
44 separate groups. LTSTDB has four deterministic folds. In each, 40
patient groups adapt the logistic score with shrinkage toward the
global fit, 20 set the risk threshold and 20 supply the test results.
Every window of a patient stays together. Each patient contributes to
the evaluation once. Score fitting uses equal patient mass.

The temporal votes use preceding predictions for retained N, S and V
beats with similar normalized RR pairs. The query beat is excluded.
Weights decay with timing mismatch and elapsed time. The past and
future windows extend five minutes, and the local window extends
45 seconds on each side. Each vote is weighted S mass divided by one
plus total mass. Two of three votes must exceed 0.18 in the first
rule. The complete recording is required for offline inference.

## Domain-conditional conformal calibration

Within a domain the patient loss is one if any eligible change is
wrong. Each calibration patient contributes the largest eligible
non-S score across all their intervals, or zero when no such score
exists. The cutoff is the order statistic at
`ceil((n + 1) × (1 − 0.05))`. The score must strictly exceed it.
Insufficient calibration size forces abstention. SVDB had 19 risk
groups and European ST-T had 20. The 20 risk groups in each LTSTDB
fold were drawn from the other patients in that database.

The original SVDB threshold was 0.62883. European ST-T and all four
LTSTDB folds had a zero cutoff because no eligible negative reached
the order statistic. Eligibility and built-in score floors still
applied. The LTSTDB cutoff blocked no changes. Its 31 recoveries
cannot be attributed to the order statistic. The nominal 5% level
requires exchangeable patient groups and a fixed rule. Sparse eligible
cases, database reuse, differing coverage and subsequent revisions
preclude a general risk guarantee.

## What changed after evaluation

The original rule moved three N to S in 852 and recovered no S there.
Commit `3ee0551` recorded a revised vote check and
[priority cutoffs](results/piv-guard.json). It requires median S
support above 0.60 or a distant V neighbor. For recurrent shapes a
separate route requires all votes above 0.55, at least ten S neighbors
with close RR pairs and supporting morphology and metric margins.
The decision priority adds ten times the refined S/V log distance ratio
to the new log odds before applying the sigmoid. It is a ranking
statistic. The revised SVDB cutoff is 0.77206. This revision was
informed by 852 and historical calibration outcomes.

That version lost one true V in the fitting record SVDB 841. The
final veto preserves an ordinary V match if its V neighbor is close
and its calibrated score does not exceed the original cutoff.
The [record archive](results/piv-records.json) and
[summary](results/piv-summary.json) retain `locked`, `before_veto` and
`full` results. The veto removed that error without changing the
31 LTSTDB corrections. The revised policy requires independent
replication before deployment.

## Calibration and controls

We compare scores on exactly the remaining candidates after the
previous corrections. This changes the denominator from the previous
study's pre-correction table. Each candidate-bearing patient has
equal mass. Expected calibration error (ECE) uses ten equal-width
bins. Lower values are better. The controls refit the score and
thresholds with the specified component removed.

| LTSTDB variant | Log loss | Brier | ECE | Correct / wrong |
| --- | ---: | ---: | ---: | ---: |
| Previous score | 0.3039 | 0.0961 | 0.1159 | Baseline |
| Global score without LTSTDB fitting | 0.2877 | 0.0923 | 0.1156 | Score only |
| Without metric | 0.2625 | 0.0826 | 0.0890 | 22 / 0 |
| Without patient penalty | 0.2166 | 0.0672 | 0.0812 | 31 / 0 |
| Without temporal voting | 0.1970 | 0.0643 | 0.0644 | 22 / 0 |
| Combined | 0.1968 | 0.0641 | 0.0693 | 31 / 0 |

Temporal voting recovered nine additional S. The no-vote control
had lower ECE. In LTSTDB, log loss improved in 14 of 19 groups.
Excluding s3077, ECE fell from 0.0957 to 0.0749. In the other SVDB
test groups it fell from 0.1152 to 0.0953. In 852 alone, log loss
worsened from 1.187 to 1.274 despite the three revised corrections.

The [paired bootstrap](results/piv-calibration.json) used 10,000
resamples of patient groups with fixed out-of-fold predictions.
The LTSTDB 95% intervals for new minus previous values were −0.249
to −0.009 for log loss and −0.082 to +0.003 for Brier score.
These intervals omit model refitting uncertainty. Only two groups
benefited from automatic changes.

## Additional intervals and reproduction

An additional LTSTDB range request returned HTTP 403. The
[100 extra intervals](../../configs/piv-extra.json) instead span 55
hours from 90 European ST-T, seven Long-Term ECG and three Long-Term
AF records. We excluded the original interval and both earlier
follow-ups, then selected the remaining complete half hour or hour
with the most S references. These are returning patients. Of 72
intervals outside training and fixed calibration groups, 96 beats
reached the layer. None were S. Across all 100 intervals, six S
called V were outside the candidate grid. These intervals supply
no evidence for S recovery.

Start from the [previous study's caches](morphology_risk.md#reproduction).
Keep ECG and CSV files local. Rebuild in a scratch checkout.

```sh
uv run --locked --group deep python -m scripts.piv_extra
uv run --locked python -m scripts.piv_cache
uv run --locked python -m scripts.piv_train
uv run --locked python -m scripts.piv_guard
uv run --locked python -m scripts.piv_report
uv run --locked python -m scripts.piv_calibration
uv run --locked python -m scripts.piv_sensitivity
uv run --locked python -m pytest -q tests/test_piv.py
uv run --locked --group deep python -m scripts.piv_review signal.csv --leads A B --fs 128 --patient svdb-852 --output audit.csv
```

Supply the actual lead names, sampling rate and canonical group ID.
The research CSV rejects fixed training and calibration IDs. LTSTDB
uses the stored outer fold for the supplied patient. Unrecognized
LTSTDB IDs and unsupported domains retain previous decisions.
The CSV separates probability, votes, metric margin, original flag,
revised priority, cutoff, route and research decision. Replay matched
all 2,670 positions and prior decisions and all 77 candidate rows in
852. The stable deployment assets were left intact.
