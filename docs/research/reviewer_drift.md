# Reviewer drift, robust F evidence and V safeguards

**Decision.** Keep current inference and default review behavior unchanged.
Screened is an optional research queue. With equal weight on sudden
degradation of A and B it reduced additional false F by 17% and incorrect
changes to V by 19% compared with the earlier exploratory Residual2.
Performance depends on which reader changes. Neither class safety nor
patient coverage is guaranteed.

## Matched comparison

The [additional experiment](results/rd-comparison.json) uses 256 new
paired draws per scenario with random stream 13. It adds a rotation
control called Matched with identical review thresholds and monitoring
disabled. Screened uses Balanced routing, but a low-prior response enters
its monitor only after an earlier non-F, non-Q reply from the same
recording. This reduces alerts from initial discoveries in F-enriched
cohorts. High-prior monitoring is unchanged. The check is exploratory.
Only the simulation seed is new.

Mean results for sudden degradation, assuming A and B equally likely
to be affected, follow. This equal weighting is an analysis choice.
It does not estimate how frequently either event occurs in practice.
The comparison uses one 499-read cap across eight separate budgets.
Each run gave all 149 recordings at least two primary queries.

| Policy | True F | False F | Correct V changed | Records helped |
|---|---:|---:|---:|---:|
| Previous Residual2 | 64.18 | 24.07 | 4.08 | 25.47 |
| Matched rotation | 63.69 | 23.94 | 4.00 | 25.44 |
| Screened | 64.68 | 19.99 | 3.30 | 25.64 |

The following pairs show Residual2 → Screened. True and false F are
additional decisions relative to automatic predictions.

| Scenario | True F | False F | Correct V changed | Records helped |
|---|---:|---:|---:|---:|
| Correct replies | 84 → 84 | 0 → 0 | 0 → 0 | 30 → 30 |
| Stable moderate | 71.84 → 71.71 | 8.07 → 8.08 | 1.18 → 1.12 | 27.10 → 27.10 |
| Abrupt A | 56.59 → 64.13 | 39.80 → 19.69 | 6.86 → 3.27 | 23.84 → 25.72 |
| Abrupt B | 71.78 → 65.23 | 8.34 → 20.29 | 1.29 → 3.33 | 27.10 → 25.56 |
| Gradual A | 62.38 → 67.06 | 26.96 → 16.27 | 4.46 → 2.62 | 25.20 → 26.27 |
| Both degrade | 63.20 → 62.85 | 15.84 → 15.84 | 2.52 → 2.50 | 25.18 → 25.18 |
| Skills reverse | 68.66 → 71.52 | 9.34 → 8.05 | 1.55 → 1.09 | 26.60 → 26.82 |

Residual2 always sends tied primary reads to A. It largely escapes
B-only degradation and bears the full burden of A-only degradation.
Relative to Matched rotation, Screened prevented 4.16 false F under
abrupt A (Monte Carlo standard error 0.23) and 3.74 under abrupt B
(0.22). Corresponding true F gains were 1.24 and 0.72. Under gradual
A the false F reduction was 1.04 (0.13). Joint degradation left no
better reader to route to.

Pooled V F1 changed by +0.002703 percentage points for abrupt A,
−0.002392 for abrupt B, +0.001621 for gradual A and −0.000021 under
stable moderate errors versus Residual2. The stable scenario had fewer
incorrect changes to V but also fewer corrections of false V calls.
No S calls were changed. Preserving the mean beneficiary count does
not ensure retention of individual records. Under reversal, Screened
lost 0.58 previous beneficiaries and gained 0.80 on average.

## Initial findings and rejected alternatives

The first monitor alerted on A in four cohorts even with perfect
replies. Balanced reduced this to one, and Screened still produced one.
Under stable moderate errors Screened averaged 0.62 A and 0.32 B alerts
over eight cohorts. These are counts of flagged reader-cohort pairs.
The monitor cannot establish whether a person made an error. Case mix,
model calibration and short queues limit detection. There is no
prospective evidence for using these alerts to assess individual staff.

* With perfect responses, locking all original V calls prevented every
  V change but retained just 55 additional F in 21 records versus 84
  in 30 for Guarded. Guarded and Audit produced the same primary
  moderate counts. The weak V veto alone showed no benefit there.
* Under abrupt A in the first run, Guarded produced 26.15 false F,
  Rotate 23.28 and Balanced 22.15. Under gradual A those counts were
  19.56, 16.82 and 16.99. Rotate uses different audit thresholds from
  Balanced. This motivated the matched comparison above.
* In the fresh abrupt A run Balanced reduced false F from 38.98 to
  22.01 versus Residual2, while increasing true F from 56.90 to 63.93.
  The Supported exception did not increase true F there and slightly
  increased V errors. It remains disabled in the offline command.

## What the simulation measures

[Local protocol aba896d](results/rd-frozen.json) fixed the original
monitor, contamination settings, six controls or ablations plus the
guarded policy, seven scenarios and two random streams before replay.
The study uses the same eight training-disjoint cohorts and the
[development prior and reader audits](reviewer_consensus.md) as before.
No new patients or clinician logs were collected. Patient identities
cannot be linked across databases. European ST-T and Leipzig were
enriched for F. Coverage means records with at least one additional
correct F. Access counts records with at least two primary queries.
Budget is a cap on reads, including second opinions. There is no
transfer across cohorts and no additional labeled stream for monitoring.

Within each cohort we simulated two reviewers. The original, moderate
profile misses 10% of F and calls 2% of non-F beats F. Each cohort resets
the detector. At the end of the first 35% of available slots (rounded
down), the abrupt scenario changes A to 25% misses and 14% false calls.
The gradual scenario interpolates from 20% of slots onward. Shared
degradation takes both to 20% and 5% after 35% of slots. Reversal swaps
the original complementary skills after 35%. Correlated errors repeat
the first vote half the time. The mirror scenario added after inspection
degrades B alone. The fixed-reader comparator then has an advantage
because ties always go to A.

Each simulation draws paired uniforms by cohort, recording, peak and
stage. The reference label is visible only to the simulator and scorer.
Slot count drives changes in synthetic skill, including for secondary
reads. The fixed historical audits never see the future error schedule.
The [results](results/rd-summary.json) contain 256 draws per scenario
and two more 256-draw runs for moderate, abrupt and gradual changes.
The primary stream uses the previous study's seed suffix 9. Repeat uses
11. Fresh uses 12 and was added after inspecting the first two streams.
The primary and repeat labels describe the random streams. Balanced,
Supported, the mirror scenario and the fresh run are exploratory.
Rerunning error draws checks simulation variability on the same records.
It cannot establish generalization to new patients or to real clinicians.

The replay checks the original Conservative and Residual2 means on
perfect, moderate and correlated replies. It tracks patient gains and
losses relative to Residual2 within each draw. The archive reports
paired mean differences, Monte Carlo standard errors and empirical
2.5th and 97.5th percentiles. Precision, recall and F1 use summed
confusion matrices across recordings and draws. Class harm counts
previously correct calls changed incorrectly. A false F may also arise
from a referral, an already incorrect call or an extra peak.

## Monitoring and aggregation

* Estimate the probability of a positive response as p·sensitivity +
  (1 − p)·false-call rate using the development F prior p and the
  audited reader stratum. Accumulate separate one-sided log likelihood
  ratios for an increase in false calls by 15% of remaining headroom
  and a 35% relative reduction in sensitivity. Reset negative sums to
  zero, skip Q, and latch an alert at log(8) after at least six eligible
  primary responses. Secondary votes do not train the monitor. Alerts
  concern response patterns. A change in the patient mix or a poor
  prior can create the same pattern as reader drift.
* Guarded selects the minimum expected error reader among unflagged
  readers. Static disables monitoring. Audit removes the weak V veto.
  Lock V preserves every original V. Rotate uses strict alternation
  without alarms. If all readers are flagged, primary routing falls back
  to the full pool and no flagged reader can give a second opinion.
* Balanced and Supported rotate among available readers. Per reader and
  recording they use at most one low-prior observation (p ≤ 0.2) for
  excess calls and one high-prior observation (p ≥ 0.6) for deficits.
  Positive log increments are capped at one so a crossing needs evidence
  from at least three records. This limits repeated evidence from a
  single morphology and also reduces power in small cohorts.
* Use a conservative lower posterior for F. For a positive answer use
  sensitivity scaled by 0.95 and inflate the false-call rate by 0.75%
  of its remaining headroom. For a negative answer increase sensitivity
  by 5% of its remaining headroom and scale the false-call rate by 0.95.
  Apply the likelihood ratio to prior odds. For a second vote use the
  smaller posterior under independence and 50% copying. These bounds
  reflect chosen perturbations and do not guarantee calibration.
* Spend remaining slots after primary acquisition. A second read must
  come from a different eligible reviewer. Rank by expected errors
  avoided, doubling priority for proposed V overrides. For a positive
  vote require at least two other non-F, non-Q responses in that record
  to queue a check. Thresholds on the lower posterior are 0.80 for V
  and 0.70 otherwise, reduced to 0.70 and 0.60 for the exploratory modes.
  Under that same history condition, a V override below 0.50 needs
  corroboration even when the budget is exhausted. A single positive
  can still change other unreviewed cases.
* Two positives require a lower posterior of at least 0.50. Q on a
  requested repeat withholds the change. A split vote outside V needs
  at least 0.75 and an explicit F answer. Original S is ineligible.
  Only the simulation-only Supported variant allows a split V change.
  It requires a negative first response, a positive repeat, two other
  primary F answers on that record and a lower posterior of at least
  0.85. Second opinions never rewrite the primary acquisition history.

## Reproduction and offline operation

Use the repository root and the locked environment. The two report
commands compare regenerated results with the archived JSON. Use
`--write` only when intentionally regenerating artifacts.

```sh
uv run --locked python -m scripts.rd_report
uv run --locked python -m scripts.rd_report --comparison
uv run --locked python -m pytest -q tests/test_reviewer_drift.py
```

The [existing coordinator workflow](reviewer_consensus.md#reproduction-and-optional-offline-research-queue)
accepts four additional modes, guarded, balanced, screened and lock_v.
Use independently adjudicated audits and keep all recordings, answers
and reviewer pseudonyms local. The existing default is adaptive.
Monitored modes replace the posterior field with `lower_posterior`
and append `drift_alarm`. A value of 1 marks the primary response
triggering the reader's first alert. Restarting with a different
history, batch order or mode can change the next request. Send only
the requested waveform and request details to a blinded reader.
All changes are provisional until the coordinator receives no more
requests. The modes can accept a split vote outside V.

```sh
uv run --locked --group deep python -m scripts.rc_review batch.csv --audit audit.csv --mode screened --budget 50 --output first.csv
uv run --locked --group deep python -m scripts.rc_review batch.csv --audit audit.csv --mode screened --budget 50 --answers answers.csv --output next.csv
```
