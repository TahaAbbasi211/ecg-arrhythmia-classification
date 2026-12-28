# Morphology retrieval, adaptive prototypes and patient-level risk

**The revised offline rule reduced S beats called V in SVDB 852 from
56 to 53.** The three corrected peaks were 335744, 535343 and 592925
on the 360 Hz grid. The first rule also moved three true N to S. We
used these errors to revise the rule, so 852 is a retrospective case.
The production model and default output are unchanged.

SVDB test log loss, Brier score and expected calibration error improved
on average. The locked rule made no corrections in the 238 historical
groups outside the fitting, score, risk and target sets. A later
exploratory extension corrected one S in SVDB 844 and one in LTSTDB
s20611 after inspection of historical outcomes. The revised rule made
no changes in another 104 windows. **Automatic recovery in previously
unseen patients remains unconfirmed.**

## Paired decisions

The comparator is the [cross-patient retrieval study](cross_patient_retrieval.md).
Each policy can move retained V predictions to S on the same peaks.
Of the 56 errors in 852, 49 were present among the remaining 80
candidates. Seven were outside this layer's reach. One-to-one matching
at 100 and 150 ms gave the same three new corrections.

| 852 at 100 ms | Previous | Revised research rule |
| --- | ---: | ---: |
| S called V | 56 | 53 |
| S precision | 82.21% | 82.42% |
| S recall | 64.80% | 65.73% |
| S F1 | 72.47% | 73.14% |
| V precision | 8.11% | 8.33% |
| Correct V | 9/9 | 9/9 |

N and F calls were unchanged. There are no reference F in 852. Across
1,348 windows in 401 groups, the revised rule made seven changes in
five groups. All were correct S under both tolerances. No group or
window lost N, S or F precision, recall or F1, or any true V. No changes
fell outside annotation coverage. This is a replay result with very
few interventions.

| Subset | Groups with candidates / total | Candidates | Initial correct / wrong | Revised correct / wrong |
| --- | ---: | ---: | ---: | ---: |
| Bank | 58 / 95 | 9,361 | 1 / 0 | 1 / 0 |
| Score calibration | 31 / 43 | 5,674 | 1 / 4 | 0 / 0 |
| Risk calibration | 20 / 20 | 7,916 | 1 / 0 | 1 / 0 |
| Target 852 | 1 / 1 | 80 | 3 / 3 | 3 / 0 |
| Historical held-out groups | 47 / 238 | 5,939 | 0 / 0 | 2 / 0 |
| Later intervals in returning groups | 10 / 89 | 766 | 0 / 0 | 0 / 0 |
| Paced MIT-BIH stress test | 0 / 4 | 0 | 0 / 0 | 0 / 0 |

The 238 groups include 18 SVDB groups with 92 S called V and 80
LTSTDB groups with 200. The exploratory extension lowered these counts
to 91 and 199. They remained separate from all fitting and threshold
sets, but historical labels influenced the extension. The initial rule
preserved all 47,449 true V in the 238 groups. Applying the same score
threshold alone would have lost 95 V there.

## Retrieval and refinement

Each example consists of 26 standardized rhythm and shape features and
128 frozen ECG embedding values. We reuse the previous fitting bank,
exclude the query ID, emphasize width, timing, QRS and pre-QRS shape
and downweight the other context fields. The ranking averages the
three nearest distinct donors per outcome. Multiple examples from a
single donor can only contribute once.

For each query, donor and outcome, the prototype moves from the class
mean toward its closest stored exemplar. The exemplar weight is
`0.25 + 0.5 × sigmoid(3 × (distance to mean − distance to exemplar))`.
This updates a temporary vector per query. Stored prototypes stay
fixed, and test labels never enter this calculation. S versus other
and S versus V log distance ratios feed logistic recalibration together
with the preceding Transformer and retrieval-only log odds. The
calibrator gives equal total weight to each contributing group and
shrinks toward a 40/60 mixture of the two log odds.

The fitted model assigned little direct weight to refined distance
ratios. Their larger role was in deciding which changes to allow.
Static means gave SVDB log loss 0.3103 and LTSTDB log loss 0.2546.
The refined model scored 0.3069 and 0.2584 respectively. Removing
prototype terms from the score gave 0.3069 and 0.2585. All three
score variants kept the same morphology checks and recovered the
same three S in 852. The evidence for a separate refinement benefit
is limited.

## What the risk threshold controls

Commit `c2a6b28` froze the [coefficients, partitions and risk maxima](results/mar-frozen.json)
before this experiment scored the target or held-out groups. The risk
sample used a deterministic hash ordering of eligible non-SVDB groups
from the older test, long and additional partitions. All windows of
each selected patient were pooled. LTSTDB, 852, the donor bank and
the score-fitting patients were excluded. Prior project stages have
used these databases. Patient mappings pool known repeated records.
Elsewhere record identifiers are proxies.

The loss is one if a patient has any incorrect new S decision. For
each risk patient we take the maximum score of eligible non-S beats
at 100 ms, using zero if there is none. For this monotone binary loss
the conformal rule uses rank `ceil((n + 1) × (1 − alpha))`, abstaining
if the rank exceeds the sample size. At a nominal 5% risk and 20
patients the cutoff was the largest maximum, 0.61694665. Acceptance
requires strict exceedance. This blocked all three proposed V losses
on the risk sample. The threshold concerns a new exchangeable patient
with comparable observation coverage. The databases differ, the
records have been reused and only 20 groups set the cutoff. We cannot
claim a 5% guarantee on other sources, individual patients or at 150 ms.

Commit `354937c` fixed a [revised rule](../../src/mar_guard.py) before
scoring the extra windows. The restricted rule only removes initial
flags. It requires S/V margins above 0.08 for morphology and 0.11
for refined prototypes. This veto retained three correct changes in
852 and removed its three incorrect flags. The separate local route
allows strong S versus V separation within a recording when cross-patient
margins are near zero. It added three historical changes, including the
two in the held-out groups. **The conformal bound does not cover this
extension.** The [record archive](results/mar-records.json) and
[paired summary](results/mar-summary.json) separate the initial rule
(`locked`), its subset (`restricted`), the extension alone (`local`)
and the combined research decision (`full`).

## Calibration by source

Metrics use binary S outcomes on residual candidates with equal patient
mass. Expected calibration error (ECE) pools those weights in ten
equal-width bins and sums absolute differences between predicted and
observed S mass.

| Cohort | Score | Log loss | Brier | ECE |
| --- | --- | ---: | ---: | ---: |
| SVDB test | Previous joint | 0.5279 | 0.1663 | 0.1995 |
| SVDB test | Earlier Transformer | 0.3321 | 0.1007 | 0.0681 |
| SVDB test | Refined | 0.3069 | 0.0979 | 0.0817 |
| LTSTDB | Previous joint | 0.2668 | 0.0812 | 0.0623 |
| LTSTDB | Refined | 0.2584 | 0.0787 | 0.1017 |

Only five of twelve candidate-bearing SVDB groups improved in log loss.
The [paired bootstrap](results/mar-calibration.json) resampled whole
patients 10,000 times. The 95% interval for refined minus previous
log loss was −0.571 to +0.057 in SVDB and −0.057 to +0.026 in LTSTDB.
Both include zero. LTSTDB ECE worsened, and SVDB ECE remained above
the earlier Transformer's. The aggregate improvement is uncertain.

## Additional evaluation and reproduction

A request for additional LTSTDB signal ranges returned HTTP 403. The
[extra sample](../../configs/mar-more.json) instead covers 55 hours
in 90 European ST-T, seven Long-Term ECG and three Long-Term AF records.
We skipped the initial half hour of European ST-T and the first six
hours of the long recordings, plus the interval already used in the
multiscale study. We took the remaining complete half hour or hour with
most S references, breaking ties by earliest start. The intervals were
selected with labels and enriched for S. Of the 100 later windows, 95
were outside risk calibration. Those yielded only 278 candidates and
ten recoverable S. The four paced MIT-BIH records 102, 104, 107 and 217
were outside the preceding retrieval study. They contributed no
eligible candidates, so they cannot demonstrate recovery.

Start with the [preceding caches](cross_patient_retrieval.md#reproduction).
Keep ECG, intermediate and CSV files local. Regenerate in a scratch
checkout.

```sh
uv run --locked --group deep python -m scripts.mar_more
uv run --locked python -m scripts.mar_freeze
uv run --locked python -m scripts.mar_report
uv run --locked python -m scripts.mar_calibration
uv run --locked python -m pytest -q tests/test_mar.py
uv run --locked --group deep python -m scripts.mar_review signal.csv --leads A B --fs 128 --patient svdb-852 --output audit.csv
```

Supply the actual lead names, sampling rate and canonical group ID.
The offline CSV rejects known donor, score and risk groups. It shows
the previous decision, two scores, morphology and refined margins,
threshold, rank, initial flag, route and research decision. The replay
matched 2,670 peak positions and prior decisions and all 80 recalibrated
scores for 852. The next independent test needs new patients with
confirmed S among residual V, with the routes fixed before scoring.
