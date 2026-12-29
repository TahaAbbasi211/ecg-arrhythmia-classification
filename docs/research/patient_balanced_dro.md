# Patient-balanced metric learning for residual S beats called V

The exploratory rule recovered 20 S beats in four patients outside the
new fitting and calibration sets. Twelve were outside LTSTDB s3077.
The prior [temporal voting study](patient_metric_voting.md) had recovered
31 in two patients on the same 691 windows. Across both studies, five
patients benefited. The contribution from s3077 fell from 30/31 (96.8%)
to 38/51 (74.5%). This remains a concentrated result.

**Evidence boundary.** The first decision rule failed. Historical labels,
including errors from 852 and the held cohort, informed the revised
rule. The revision was committed before evaluating the new decisions
on 70 additional hours. The rule made no changes there. No new patient cohort
confirmed the improvement. The stable deployment model remains unchanged.

## Study design

The source comprises 401 canonical patient groups. The protocol keeps
all windows of a patient together. It allocates 95 groups for the metric,
83 for calibration, 222 for evaluation and SVDB 852 for a separate
diagnostic. LTSTDB is entirely outside both new fitting stages. The
upstream temporal model retains its patient-disjoint LTSTDB folds.
Historical patient groups have already appeared in earlier research.

1. Reconstruct prior predictions and keep only remaining V candidates.
   There are 9,360 training examples from 58 groups with candidates.
   Each vector combines evidence from the existing 86 descriptors
   and 128 encoder coordinates. Compute patient-balanced centers and
   scales. Average each class within a donor, then average the donors.
   For every training anchor, remove the entire anchor patient from
   its comparison prototypes. Learn a nonnegative diagonal squared
   distance for S versus V and S versus the remaining classes.
2. Minimize the entropy-regularized maximum of mean within-patient
   logistic losses, with temperature 0.12 and squared weight penalty
   0.15. Compare with mean patient risk and beat-weighted training.
   Worst training loss fell from 1.386 with equal patient weighting
   alone to 0.640 with group DRO. The beat-weighted control scored 2.514.
3. Fit 52 constrained logistic calibrators on 15,139 candidates. Each
   omits one contributing calibration patient. Inputs are the prior
   log odds, two learned margins, median temporal vote and an intercept.
   Each calibration patient uses their omitted fold. Test patients use
   the arithmetic mean of fold probabilities. The initial cutoffs exceed
   the largest out-of-fold negative score by 0.02, subject to floors.
   This exclusion applies to the new calibrator. Upstream models are
   frozen and some calibration patients were used in earlier stages.
   Thresholds use all out-of-fold outcomes, so calibration-set decisions
   cannot measure generalization.
4. Commit `62b49ba` fixed these models and the initial gates. In the
   222-group cohort the initial rule recovered 28 S but moved one N
   to S. In 852 it moved three N and recovered zero S. Across all
   windows it also lost one true V. Keep that rule as `locked`.
5. Commit `8386e7d` fixed the exploratory replacement. It retains
   the sustained route and introduces alternatives based on joint
   prototype margins, prior morphology retrieval or stringent agreement
   of past, future and local votes. These alternatives bypass the
   initial cutoffs. The rules use no patient identifier or reference
   labels at inference. They are retrospective heuristics with no
   statistical guarantee. The CSV exposes both decisions.

## Paired decisions

The primary comparison uses a 36-sample match at 360 Hz. At 54 samples
the revised rule recovered the same counts with zero incorrect changes.
The archive verifies the prior confusion matrices against the previous
study in all 1,448 historical windows. Every revised change was a
reference S previously called V. N and F metrics and V recall were
unchanged per window and per patient at both tolerances.

| Comparison | Groups | Windows | S called V before | After | Patients helped |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical held cohort | 222 | 691 | 479 | 459 | 4 |
| Same groups including earlier follow-ups | 222 | 763 | 484 | 464 | 4 |
| Above excluding s3077 | 221 | 760 | 375 | 363 | 3 |
| LTSTDB | 80 | 258 | 168 | 158 | 2 |
| LTSTDB with upstream calibration refit excluding s3077 | 79 | 255 | 59 | 57 | 1 |
| SVDB 852 diagnostic | 1 | 1 | 50 | 49 | 1 |
| Reserved hours | 6 | 70 | 15 | 15 | 0 |
| All windows including development | 401 | 1,518 | 2,828 | 2,763 | 10 |

Rows overlap. Sensitivity runs are excluded from the total. The refit
uses the previous study's saved folds after removing s3077 from every
LTSTDB calibration, threshold and evaluation set. No new metric or
calibrator used s3077. The two remaining LTSTDB corrections were in
s3073. Exclusion cannot undo historical rule selection.

In the 691-window cohort, 49 groups had 5,717 candidates including
251 actual S beats. The four beneficiaries were s3077 (8), s3073 (2),
SVDB 876 (4) and SVDB 892 (6). SVDB 852 is separate and had 43 eligible
errors out of 50. Its single recovery came from the timing branch at
sample 343126, with score 0.5044 and both metric margins negative.
This borderline result warrants independent replication.

| Metric in the 691 windows | Previous | Revised |
| --- | ---: | ---: |
| S precision | 52.958% | 53.013% |
| S recall | 52.116% | 52.233% |
| S F1 | 52.534% | 52.620% |
| V precision | 75.204% | 75.227% |
| V recall | 93.146% | 93.146% |

## Controls and uncertainty

| Scoring model with revised rules | Correct | Incorrect | Patients helped | Mean NLL | Worst NLL | Mean Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior probabilities before this layer | — | — | — | 0.20745 | 1.05737 | 0.06187 |
| Beat-weighted | 21 | 3 | 2 | 0.21133 | 1.16374 | 0.06431 |
| Patient-balanced | 21 | 0 | 4 | 0.20865 | 1.19525 | 0.06355 |
| Patient-balanced with DRO | 20 | 0 | 4 | 0.20511 | 1.11060 | 0.06200 |

The three beat-weighted mistakes lost V. The balanced control recovered
one more beat than DRO. DRO improved worst-patient log loss relative
to both controls, but worst loss exceeded the prior score. Overall
Brier deteriorated slightly. Log loss rose in 16 of 49 patients and
Brier rose in 15. Across 10,000 paired patient bootstrap draws the
95% intervals for mean changes were −0.01158 to +0.00769 for log loss
and −0.00345 to +0.00381 for Brier. These descriptive intervals
condition on the fitted models and omit rule-selection uncertainty.

In LTSTDB, mean Brier improved from 0.06539 to 0.06419. In the refit
without s3077 it improved from 0.08009 to 0.07740. In held SVDB it
worsened from 0.08253 to 0.08656, and in 852 from 0.45367 to 0.48049.
The probability estimates need further evaluation before use.

The temporal test covers all remaining complete hours after the
initial six hours and three previous follow-up windows in four LTDB
and two Long-Term AF records. Input hashes and interval overlap are
checked. An earlier study used block-level S counts to select a
high-S follow-up from each record, so the remaining hours are a
selected sample. These six returning groups supplied 3,103 candidates, six
of them S. Nine other S errors were outside the grid. Mean Brier
rose from 0.02231 to 0.02297. The next evaluation should freeze the
rules and collect new patient groups with eligible S errors in both
SVDB-like and LTSTDB-like recordings.

## Reproduction

Start with the [temporal voting caches and sensitivity fits](patient_metric_voting.md).
Keep raw signals, intermediate arrays and CSVs local. Rebuild in a scratch checkout.

```sh
uv run --locked --group deep python -m scripts.pbd_extra
uv run --locked python -m scripts.pbd_cache
uv run --locked python -m scripts.pbd_train
uv run --locked python -m scripts.pbd_report
uv run --locked python -m scripts.pbd_risk
uv run --locked python -m pytest -q tests/test_pbd.py
uv run --locked --group deep python -m scripts.pbd_review signal.csv --leads A B --fs 128 --patient svdb-852 --output audit.csv
```

Supply the actual lead names, sampling rate and canonical group ID.
The review command rejects known fitting and calibration patients.
It requires the full recording because temporal features look ahead.
Replay matched 2,670 positions and prior labels, 74 pairs of scores
and margins, flags, routes and decisions in 852.

Review the [frozen parameters](results/pbd-frozen.json),
[window counts](results/pbd-records.json), [paired results](results/pbd-summary.json)
and [patient-level uncertainty](results/pbd-risk.json).
