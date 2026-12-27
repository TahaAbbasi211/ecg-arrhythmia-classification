# Contextual bandits for shared F review

**Decision.** Keep the automatic classifier and the previous review default
unchanged. The primary bandit fell short on Long-Term ECG and European
ST-T. An exploratory revision retained the 26 Long-Term ECG recoveries and
reached two additional patients across Leipzig and European ST-T at the
same cohort budgets. Neither gain in breadth has independent confirmation.
All data here appeared in the [previous study](diverse_review.md).

## Workload and patient coverage

The reference uses Outreach on Long-Term ECG and Graph Coverage elsewhere.
These choices and their actual previous workloads set the ceilings before
replay in [commit 529a376](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/529a376).
Each cohort has one shared budget. Unused requests expire. No requests
transfer across databases. Cells give **additional F / requests (patients
or records with at least one recovery)**. Each query costs one even if
the answer is Q or an unmatched detection. The simulations assume the
reviewer supplies the exact annotation. They measure neither clinical
review time nor performance under incorrect answers.

| Cohort | Reference | Frozen bandit | Exploratory Economy |
|---|---:|---:|---:|
| Long-Term ECG | 26/48 (3) | 22/48 (3) | 26/48 (3) |
| European ST-T | 15/47 (7) | 16/47 (5) | 15/47 (8) |
| Leipzig | 15/47 (6) | 14/47 (7) | 15/47 (7) |
| SVDB | 9/253 (5) | 8/253 (4) | 9/223 (5) |
| Strict MIT-BIH DS2 | 10/75 (4) | 13/75 (4) | 14/75 (4) |
| NSRDB trimmed | 3/9 (2) | 3/9 (2) | 3/9 (2) |
| Long Term AF | 0/50 (0) | 0/50 (0) | 0/45 (0) |
| SLPDB | 2/5 (1) | 2/5 (1) | 2/5 (1) |
| All eight | 80/534 (28) | 78/534 (26) | 84/499 (30) |

Economy saved 35 requests (6.6%), all in SVDB and AF controls. The four
extra recoveries came from MIT-BIH. The three target datasets used their
full 142 requests. In Long-Term ECG, the same three records contributed
11, 9 and 6 additional F. With verification, F recall was 527/2,908
(18.12%) and precision was 527/901 (58.49%). On European ST-T and Leipzig
the number of recovered beats stayed fixed. The additional patients were
e0606 and x107. Their gains came with fewer hits on some other patients.
Treat all coverage counts as database-local. Identities cannot be linked
globally. European ST-T and Leipzig were selected for reference F presence.

For comparison, Graph Coverage alone used 515 requests for 63 hits across
27 records. Outreach alone used 474 for 71 across 25 under these ceilings.
Their original stopping rules remain in force. A round-robin scheduler
truncates the earlier traces if a cohort reaches its ceiling. All earlier
traces match the corresponding prefixes in the previous study. Economy
spent 25 more requests than this capped Outreach comparison.

### Separating choice of beat from allocation

When both methods receive exactly the shorter observed queue length for
each patient, the paired results change. This retrospective comparison
conditions on the replies and stopping decisions of both policies.

| Cohort | Requests per policy | Reference F (patients) | Economy F (patients) |
|---|---:|---:|---:|
| Long-Term ECG | 48 | 26 (3) | 26 (3) |
| European ST-T | 44 | 14 (7) | 13 (8) |
| Leipzig | 41 | 13 (6) | 12 (6) |

Leipzig's extra patient depended on allocation. With the same individual
lengths the gain disappeared and one fewer F was found. The European
coverage gain remained with one fewer F. This evidence does not establish
that candidate ranking alone improved.

We also reran scheduling from scratch after omitting each patient, scaling
the limit by the remaining cohort size and rounding to the nearest integer.
The European advantage remained in 13 of 14 runs (44 requests available)
and the Leipzig advantage in 9 of 10 runs (42 available). Omitting the
newly reached patient erased each advantage. In Long-Term ECG at a limit
of 41, coverage tied in all seven runs, with one fewer recovery in four
runs and equal counts in three. This is a sensitivity analysis on reused
data. The runs overlap and are not independent replications.

### Smaller budgets

At 90% of each ceiling, rounded down, Economy used 474 requests to find
68 F across the same 30 contributing records by count. The target results
were 21/43 (3) on Long-Term ECG, 11/42 (8) on European ST-T and 13/42 (7)
on Leipzig. At 80% the aggregate fell to 52/425 (28). Cutting review in
the target groups did not retain the 26 Long-Term ECG hits.

## How the policy works

1. Reuse patient-local graph candidates from the preceding study. The
   seed classes are N, V, X or deferred. Existing S and F decisions are
   ineligible. A patient-local contextual bandit chooses between pending
   Graph Coverage, Diverse and Outreach proposals. A proposal stream
   advances only when the bandit has obtained its requested label. A
   shared proposal consumes one query. No policy can read an unrequested
   answer. Future waveform context makes this an offline procedure.
2. Fit a ridge reward estimate on the 54 development patients using
   their existing out-of-fold graph features. Each patient with non-Q
   examples has total weight one. Features include parent class, teacher
   rank tier, teacher and combined scores, disagreement, morphology shift,
   normalized outgoing affinity and interactions. Patient identity and
   database name are absent. For each of four validation folds, fit the
   prior on the other three and use the earlier fold-specific expert
   priors. Refitting on all development patients supplies the replay
   initialization.
3. For each new patient, start with the fitted coefficient vector and
   precision matrix 3I. Apply recursive least squares to the selected
   feature vector only. The reward is one for F and zero for other
   non-Q answers. Q spends a request without updating the regression.
   Score each proposal by reward estimate plus upper confidence bonus
   and expert votes. The bonus multiplies the square root of the local
   leverage by alpha times (1 + 0.3 times the number of reviews) until
   the first F, then by alpha times 0.3 divided by one plus the hit
   count. These scores are ranking heuristics, without a calibrated
   confidence or clinical guarantee.
4. The three vote weights in the order above are 0.35, 0.22 and 0.18.
   A last candidate index at least 20,000 is a proxy for a long record.
   For those records the weights are 0.10, 0.08 and 1.00 and the cap
   is twelve instead of eight. Continuing beyond six requires two hits
   and beyond eight requires three.
5. The shared scheduler offers each active patient a first and second
   opportunity before funding a third, provided the budget and available
   candidates permit. It then ranks pending proposals by predicted
   reward, exploration, teacher score and past yield, with a bonus before
   the first hit and a penalty for repeated reviews. Exact ties use the
   pseudonym. Only the budget is shared. No patient supplies regression
   updates for another. This addresses access to review and concentration
   of recoveries. It cannot establish demographic fairness.

The [36 development settings](results/cb-frozen.json) used three requests
per patient on average in each held-out fold. Selection prioritized
patients reached, then hits outside the largest contributor, total hits
and lower cost. The winning alpha was 0.05, low-evidence floor 0.7 and
maximum unsuccessful depth five. It recovered 34 F across 11 development
patients for 162 requests. The wide control coincides with this depth.

### Exploratory changes and controls

After inspecting errors and candidate labels, we prioritized eligible
third checks, gave a further opportunity to unresolved N/V conflicts
and Q replies, and stopped earlier after negative checks on long
records. When the first two replies confirmed one N and one V, we tried
a third seed ranked by combined evidence minus half the disagreement.
Reserve uses a minimum score of 0.55 and Economy uses 0.75. Otherwise
a short non-Q negative history can favor the pending Coverage check.
These decisions reuse the evaluation cohorts, including the two extra
patients. New independent data are needed before adopting them.

* Without the primary access floor and priority adjustments, eight of
  149 records received no request. The unconstrained policy found 82 F
  across 25 records. With the adjustments all 149 received at least two
  and the primary found 78 across 26. The primary greedy and fixed-bonus
  controls each found 80 across 26. Disabling online regression updates
  gave 63 across 27. Adaptive exploration did not consistently outperform
  these controls.
* Reserve used 504 requests for 84 F across 30 records. Removing its
  third-check priority and extra opportunity reduced coverage to 26 at
  the same cost and hit count. Removing the consensus probe gave 83
  across 29 in 505. The [full results](results/cb-summary.json) retain
  all policies, budget comparisons and paired records. The totals arrays
  list requests, recoveries, patients helped, patients unserved, patients
  with at least two queries and hits outside each cohort's largest
  contributor. Reduced arrays list the first three and two-query access.

## Reproduction and offline batch review

Replay from the existing derived archives without downloading signals.
To retrain the initialization, first prepare the development caches
from the [previous study](diverse_review.md#reproduction) in a separate
checkout, then run `uv run --locked python -m scripts.cb_freeze`.

```sh
uv run --locked python -m scripts.cb_report
uv run --locked python -m pytest -q tests/test_bandit_review.py
```

For offline research prepare a CSV headed `patient,file,lead,second,fs`
with one unique pseudonym per patient, one file of ECG samples in mV
per row and sampling rates in Hz. Resolve paths relative to the batch
file. Leave the second lead empty for single-channel input.

```csv
patient,file,lead,second,fs
P01,first.csv,a,b,128
P02,second.csv,a,,250
```

```sh
uv run --locked --group deep python -m scripts.cb_review batch.csv --mode economy --budget 6 --output first-review.csv
uv run --locked --group deep python -m scripts.cb_review batch.csv --mode economy --budget 6 --answers answers.csv --output next-review.csv
```

The new command defaults to bandit and also supports frugal, reserve and
economy. Its output contains only queries. Append the single pending row's
patient, peak and verified label to a separate CSV headed
`patient,peak_360hz,label`. Use N, S, V, F, Q or X. Keep all files,
pseudonyms, columns, rates, budget and mode fixed. Verify input identity
separately. Resubmit the entire history in order with a new output file.
Stop when no request remains. Only an explicit F changes a decision.
The claimed preservation of N, S and V and zero additional false F follow
from perfect verification. They do not model reviewer errors.
