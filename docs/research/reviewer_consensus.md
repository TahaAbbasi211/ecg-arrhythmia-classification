# Reader reliability, Bayesian consensus and second opinions

**Research decision.** Keep deployed inference and existing review defaults
unchanged. Under moderate synthetic reader errors, immediate routing
reduced false F by 24.3% but sacrificed some recoveries and coverage.
An exploratory audit of both positive and negative answers reduced
false F by 3.5% and recovered 0.42 more true F on average with the
same beneficiaries. In a separate simulation on the same recordings
the changes were −3.8% and +0.43. These small gains came with more
incorrect changes to V. Neither policy consistently protected all
outcomes under stress.

## Fixed-budget replay

Mean counts across all eight cohorts with 10% misses and 2% false calls.
The cap was 499 reads. All 149 records received at least two primary
checks in every replay. The last column counts records with recoveries.

| Policy | Total reads | Second reads | True F | False F | Beneficiaries |
|---|---:|---:|---:|---:|---:|
| Previous Conservative | 495.80 | 0 | 71.71 | 7.86 | 27.11 |
| Single | 494.16 | 0 | 71.78 | 7.86 | 27.11 |
| Deferred | 497.12 | 2.96 | 71.59 | 7.00 | 27.03 |
| Adaptive | 497.10 | 5.01 | 70.98 | 5.95 | 26.99 |
| Residual, four negatives | 497.30 | 3.14 | 72.13 | 7.83 | 27.11 |
| Residual, two negatives | 497.33 | 3.16 | 72.13 | 7.59 | 27.11 |

Adaptive reduced false F on SVDB from 4.10 to 2.67. Leipzig accounted
for 0.52 of the 0.73 lost recoveries. Previously correct N and V
changed in error fell from 3.40 and 0.92 to 2.45 and 0.79.

The four-negative variant changed false F by −0.035 with Monte Carlo
standard error 0.033. We then tried two negatives. This reduced false
F mostly on SVDB (4.10 to 3.84). Additional Long-Term ECG recoveries
rose from 21.85 to 22.06. The two-negative variant changed correct N
and V in error 3.22 and 0.96 times on average. Each policy still made
at least one false F in every original moderate run.

### Repeat with fresh error draws

| Policy | Reads | True F | False F | Beneficiaries |
|---|---:|---:|---:|---:|
| Previous Conservative | 495.69 | 71.40 | 8.19 | 27.11 |
| Adaptive | 496.90 | 70.59 | 6.31 | 27.01 |
| Residual, four negatives | 497.14 | 71.84 | 8.09 | 27.11 |
| Residual, two negatives | 497.16 | 71.84 | 7.88 | 27.11 |

In the 512 additional simulations, paired differences for the two-negative
variant were +0.434 true F (Monte Carlo standard error 0.031) and −0.311
false F (0.034). The middle 95% of false-F differences ranged from −2 to
+1. Both moderate experiments retained the exact same beneficiary sets
as the control in every paired run. Incorrect changes to V rose from
1.01 to 1.04 on repeat. A fixed cap allowed about 1.47 more reads on
average than the control actually used.

### Sensitivity to reviewer assumptions

| Scenario | Adaptive true F | False F | Beneficiaries |
|---|---:|---:|---:|
| Correct replies | 84 | 0 | 30 |
| Mild | 78.09 | 1.45 | 28.57 |
| Moderate | 70.98 | 5.95 | 26.99 |
| Moderate with correlated errors | 71.09 | 6.93 | 27.02 |
| Stress | 54.38 | 12.38 | 23.25 |
| Complementary skills | 77.71 | 3.16 | 28.47 |
| Reversed skills, unchanged audit | 65.79 | 11.37 | 25.70 |

Under complementary skills, reader selection alone delivered 77.95
true F and 3.82 false F. Most of the advantage depends on the assumed
specialization. Reversing actual skills made routing harmful compared
with the moderate control. Under stress even the two-negative variant
lost some coverage (24.08 versus 24.15). With perfect replies adaptive
used 492 reads, the same as Single. Savings there come from the parent
stop rule. No clinical reviewer performance can be inferred.

## Study design

[Commit 8753ba0](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/8753ba0)
fixed the model, primary policies, error scenarios and audit sizes.
The [settings](results/rc-frozen.json) reference the previous
[conservative experiment](conservative_review.md). Its eight reused
cohorts contain 149 recordings disjoint from the development split.
Patient identities cannot be linked globally. European ST-T and Leipzig
are enriched for reference F. There are no new patients, real reader
audits or prospective observations in this experiment.

Each recording counts once for coverage if at least one additional F is
correctly recovered. We also count records that receive at least two
distinct primary checks. Each first or second read consumes one slot.
The original budgets sum to 499, with no transfer between cohorts.
Counts exclude automatic true F. A false F can also be an extra peak.
No S decision is eligible. Errors can still change a correct N or V.

### F prior and reader reliability

* Collect 204 Economy proposals including 36 positives from four
  patient-held-out development partitions covering 54 people. Use each
  fold's acquisition experts. Fit a regularized logistic model to four
  proposal scores, graph connectivity, priority, history length, prior
  F fraction and any earlier F. Clip the estimated probability to
  [0.005, 0.995]. This is a working prior with limited data and no
  guarantee of calibration on noisy histories.
* Estimate sensitivity and false-call probability separately for each
  reader in two strata, original N/V and all other eligible proposals.
  Independent Beta(1,1) priors give posterior predictive rates
  (TP + 1)/(TP + FN + 2) and (FP + 1)/(FP + TN + 2). Use independent
  adjudications. The queue never learns reader accuracy from its own
  decisions. Q supplies no evidence.
* Choose a reader minimizing p(1 − sensitivity) + (1 − p)·false-call rate.
  Break ties by pseudonym. There is no individual capacity limit. With
  identical profiles all primary requests go to A. The second reader
  must be different.
* Update F odds by the likelihood ratio of the response. For the second
  observation mix a 25% chance of repeating the first vote with a 75%
  chance of an independent answer. Agreement carries less weight under
  this assumption. For the primary modes, after a requested second read
  require two explicit F replies and posterior probability at least 0.5.
  A disagreement holds the original decision. Unrouted proposals use
  their single answer, including when there is no capacity left.

### Allocation

The control uses Conservative. The three new primary modes start with
the prior study's repeated-negative stop rule, called redundant in code.
Single isolates that change and reader assignment. Deferred queues
second opinions on positive answers below 0.90 posterior when expected
false calls prevented exceed expected true calls lost. It orders them by
this difference and spends unused slots only after primary acquisition.
Adaptive also permits immediate checks below 0.70, at most one per 30
budgeted slots rounded down per cohort. It reserves room for two primary
checks per recording. A rejected immediate proposal sends Q to the
bandit. Deferred decisions never change earlier requests.

Two exploratory variants were added after seeing replay results.
They spend only remaining capacity and can also revisit negative
answers. A second F must then bring the posterior to at least 0.75.
They revisit an F below 0.70 only with at least four other non-F,
non-Q answers for that record (residual), or two (residual2).
Priority is the expected reduction in classification errors. A split
vote needs an explicit F and posterior of at least 0.75. These variants
are simulation-only because they can overrule a disagreement.

### Simulated readers

For each scenario run 256 paired draws using the same random numbers
by cohort, record, peak and read stage as the earlier study. Recompute
the queue after each primary or immediate decision. Check all 11 shared
mean counts against the archived Conservative and redundant controls
where applicable. The [archive](results/rc-summary.json) includes cohort
means, differences from both controls, Monte Carlo standard errors and
empirical 2.5th and 97.5th percentiles of paired differences. A separate
512-draw moderate run changes the random stream while retaining the
same patients. This checks simulation variability only.

Construct synthetic audit counts by rounding expected mistakes in
100 F and 400 non-F examples per reader and stratum. Mild, moderate
and stress miss/false-call rates are respectively 5%/0.5%, 10%/2%
and 20%/5%. The correlated scenario copies the first answer half the
time at moderate rates. Q is unchanged. For complementary skills, A
has half the moderate error rates on N/V and B has half on other
proposals. Each has 1.5 times the rates outside their specialty.
A uniform random primary assignment has the control's marginal rates.
In the swapped scenario only actual skills reverse, leaving the audits
unchanged. This deliberately tests incorrect routing assumptions.

## Reproduction and optional offline research queue

Replay uses archived derived graphs. To refit, rebuild the
[development caches](bandit_review.md#reproduction-and-offline-batch-review)
in a separate checkout and run `uv run --locked python -m scripts.rc_freeze`.

```sh
uv run --locked python -m scripts.rc_report
uv run --locked python -m pytest -q tests/test_reviewer_consensus.py
```

Use the [batch format](bandit_review.md#reproduction-and-offline-batch-review)
with one recording per patient. Supply an independent audit CSV headed
`reader,stratum,tp,fn,fp,tn`. Include one row each for `nv` and `other`
per pseudonymous reader, with audited positive and negative examples.
At least two readers are required. No simulated skill profile is loaded
by default. Modes are adaptive, deferred and single.

```sh
uv run --locked --group deep python -m scripts.rc_review batch.csv --audit audit.csv --budget 50 --output first.csv
uv run --locked --group deep python -m scripts.rc_review batch.csv --audit audit.csv --budget 50 --answers answers.csv --output next.csv
```

Provide only the next request printed to the console and the relevant
recording to the requested reviewer. The output CSV contains previous
answers and is for the coordinator. Keep it private. The software does
not verify reviewer identity or enforce blinding. Append each reply to
a separate CSV headed `patient,peak_360hz,read,reader,label` in request
order. Labels are NSVFQX. Keep the audit, inputs, budget and mode fixed.
Replay the whole history with a new output filename. All decisions stay
PENDING until the last reply because a later audit can reverse an earlier
decision. The posterior column reports available evidence, including
the first vote if a second reviewer abstains. Keep these files local.
