# Group and patient safeguards for V during F review

The optional `group_safe` queue preserved the F recoveries of
[Symmetric](reviewer_weighting.md) and reduced erroneous V to F changes
by **4.94%** on a fresh simulation of reviewer errors. Gains came from
seven SVDB records and one European ST-T record. The other six cohorts
were unchanged. Keep the existing deployment and default research queue.
These experiments reuse the evaluation records. They cannot establish
a safety guarantee on future patients or with human readers.

## Paired results

Stream 19 uses 256 repetitions of each of nine reviewer scenarios. Both
policies used the same requests, replies and tie breaks. They averaged
495.745 reads under the original cohort budgets totaling 499. Each count
below is the mean across runs, weighting the nine scenarios equally.
True and false F count additions to the automatic output. A record
benefits if it gains at least one correct F.

| Policy | True F | False F | Benefiting records | Correct V lost | V F1 (%) |
|---|---:|---:|---:|---:|---:|
| Symmetric | 70.226 | 11.427 | 26.911 | 1.600 | 86.716469 |
| Group safe | 70.226 | 11.348 | 26.911 | 1.521 | 86.716521 |

The small pooled F1 gain reflects the large number of unchanged events.
The rule retained 182 correct V calls over 2,304 paired repetitions,
159 in SVDB and 23 in European ST-T. These counts include repeat
observations of the same beats. No true F was withheld. The same
records gained true F on both sides of every pair. N and S calls
were identical by construction.

| Cohort | Records | With reference V | V lost before | V lost after | True F added | V F1 gains / losses across 9 scenarios |
|---|---:|---:|---:|---:|---:|---:|
| SVDB | 78 | 67 | 0.94488 | 0.87587 | 7.773 | 8 / 0 |
| MIT-BIH | 21 | 15 | 0.12847 | 0.12847 | 11.445 | 0 / 0 |
| Long-Term ECG | 7 | 7 | 0.15408 | 0.15408 | 21.112 | 0 / 0 |
| NSRDB trimmed | 2 | 2 | 0.04297 | 0.04297 | 2.564 | 0 / 0 |
| LTAFDB | 16 | 13 | 0.09592 | 0.09592 | 0.000 | 0 / 0 |
| SLPDB | 1 | 1 | 0 | 0 | 1.607 | 0 / 0 |
| European ST-T | 14 | 14 | 0.09375 | 0.08377 | 13.030 | 8 / 0 |
| Leipzig | 10 | 10 | 0.13976 | 0.13976 | 12.694 | 0 / 0 |

For each level we counted every strictly worse metric among pairs with
a defined denominator. The table gives improvements / comparable pairs
against Symmetric. **No comparable pair declined** and no defined value
became undefined. Each scenario estimate pools counts over its draws.

| Level | V precision | V recall | V F1 |
|---|---:|---:|---:|
| Cohort by scenario | 16 / 72 | 16 / 72 | 16 / 72 |
| Record by scenario | 32 / 1,268 | 49 / 1,161 | 49 / 1,269 |
| Cohort by individual draw | 174 / 18,432 | 174 / 18,432 | 174 / 18,432 |
| Record by individual draw | 107 / 322,807 | 182 / 297,216 | 182 / 324,812 |

The independent evaluation unit available here is the record used as
a patient proxy. Only 129 of 149 have reference V. A missing denominator
is excluded from the respective comparison. F1 uses twice the true
positives divided by the sum of predictions and references. No true
positives with a positive denominator gives zero. Comparison tolerance
is 1e-12.

**The comparator matters.** Against Screened, which uses different
routing, V F1 fell in 15 of 72 cohort scenarios and 133 of 1,269
comparable record scenarios. The largest declines were 0.4003 and
0.4241 percentage points respectively. Against the automatic output
before any reviews, 8 cohort scenarios and 325 record scenarios lost
V F1. The new safeguard cannot undo every existing error. Blocking
every V change on the same queue reduced true F from 70.226 to 46.214.

## Selection and failure analysis

1. We used the four existing patient splits across 54 development
   records from MIT-BIH DS1 and INCART. Fifty had eligible V. A
   logistic model estimates support for retaining an original V from
   seed scores, graph composition and raw and patient-adapted
   neighbour affinities. Each patient contributes equal total weight.
   The 1,701 eligible development nodes exclude Q and include 1,162 V
   and 86 F. Evaluation references never enter the safeguard.
2. Observable groups are sparse (under 20 original V nodes in the
   review graph), typical (20–44) and dense (45 or more). Within
   each group the cutoff equals the highest out-of-fold non-V score
   across all patients. The strict comparison protects ties. A group
   without controls receives a cutoff of one. Group thresholds use
   graph density and require no evaluation cohort labels.
3. For each focal node, we simulated a single positive F answer and
   used up to two other high-ranked original V calls with development
   reference replies as context. The estimated V score is multiplied
   by `(strength + matches) / (strength + matches + conflicts)`.
   In replay, matches are other original V calls with a V primary vote.
   Conflicts count other non-Q disagreements on original V or another
   primary F anywhere in the record. A vote counts once. The focal
   vote never contributes. Actual review order and errors can produce
   different contexts from development.
4. We optimized the minimum group mean of patient-specific retained
   fractions among true V under this stress, then the group average.
   The winning regularization C was 0.1 and prior strength was one.
   The worst group retained 24.27% in development. Separate cold-start
   thresholds use scores without replies. The cold-start worst group
   retained zero. These cutoffs are empirical, with limited support
   in some groups. The final model refits on all development records.
5. Commit `cbabfe4` froze the original contextual rule and model. The
   original `group_safe` is called `contextual` in the final report.
   Stream 17 reproduced the earlier counts and V F1 for both historical
   queues. In streams 17 and 18 the contextual rule lost V F1 on four
   records and reduced true F by about 1.75 per run. A static cold
   threshold lost one true F in stream 18. Pooled cutoffs and requiring
   a matching V vote alone also failed to preserve F.
6. In `0d737a4` we restricted the veto to isolated, single-reader F
   changes from V. The patient-adjusted score must exceed both the
   cold and contextual thresholds when context exists. Another primary
   F anywhere in the record disables the veto. Two-reader confirmations
   remain intact. The policy runs once after all replies, so the queue
   cannot change. Retaining a V can only maintain or increase V recall
   relative to Symmetric but can hurt precision and F1 if that V was
   wrong. The final rule retained 239 and 289 correct V across streams
   17 and 18, respectively, with no observed losses versus Symmetric.
   Stream 19 is the subsequent fresh error stream. It shares the same
   records and tie seeds. Selection on earlier streams limits inference.

## Audit and reproduction

[Model and grid](results/gs-frozen.json) · [Paired comparisons and
ablations](results/gs-summary.json) · [Record totals](results/gs-records.json)

The record archive lists IDs in cohort order. Each `v_counts` triple
gives automatic true positives, calls and support. Each policy's
`sums` array is indexed by scenario, record and field in the indicated
order. Divide by the draw count before subtracting `harm_v` from
automatic true positives and `removed_v` from calls. The summary
includes hashes of the uncompressed paired traces. Local scratch
files contain reviewer histories and stay under ignored `runs/`.

Run from the repository root with the archived derived graphs.

```sh
uv run --locked python -m scripts.gs_trace --workers 4
uv run --locked python -m scripts.gs_trace --workers 4 --followup
uv run --locked python -m scripts.gs_report
uv run --locked python -m pytest -q tests/test_group_safety.py
```

The report command rewrites both result files. To refit separately,
rebuild the [development caches](bandit_review.md#reproduction-and-offline-batch-review)
and run `uv run --locked python -m scripts.gs_freeze` in a separate
checkout. Floating point differences can change the model digest.

For optional offline review follow the [coordinator instructions](reviewer_weighting.md)
with `--mode group_safe` and a fixed tie seed. The coordinator adds
`v_score`, `v_cutoff` and `v_retained` only for eligible final decisions.
A cutoff of one disables the veto. The value one in `v_retained` means
the proposal was blocked. All safety fields stay empty while any
request remains pending. Treat scores as ranking statistics. Keep
audit output private and separate from blinded reviewer requests.
