# Adaptive reviewer weights and class-specific F confirmation

**Decision.** Keep production inference and the default research queue
unchanged. Symmetric is the most promising exploratory option for
reducing the effect of reviewer order on V. Its pooled V recall and F1
matched or improved on Screened across nine simulated scenarios. V
precision fell slightly in three scenarios. Some individual cohorts
lost V F1. These results do not demonstrate clinical safety or a uniform
noninferiority guarantee.

## Mirrored drift with seeded ties

The [last experiment](results/rw-symmetry.json) uses 256 paired runs per
scenario on a new random stream (17). After inspecting the primary and
pooled experiments, we added Symmetric to isolate alphabetical tie
breaking. It follows Corroborated with uniform random choice only among
primary readers tied within 1e-12 of the largest scheduling credit.
Use seed 100000 times the cohort index plus the zero-based draw index.
Each direction starts with the same seed. Run decisions may diverge as
evidence changes. The seed varies across draws. A single fixed seed does
not reproduce the averages. Second-reader ties still use pseudonyms.

| Drift | Queue | True F | False F | Correct V changed | Records helped | Worse V F1 (%) |
|---|---|---:|---:|---:|---:|---:|
| Abrupt | Screened | 64.83 | 19.54 | 3.09 | 25.54 | 86.714404 |
| Abrupt | Corroborated | 65.73 | 15.94 | 2.42 | 25.88 | 86.714685 |
| Abrupt | Symmetric | 65.64 | 16.14 | 2.41 | 25.87 | 86.714821 |
| Gradual | Screened | 67.18 | 16.04 | 2.36 | 26.16 | 86.715437 |
| Gradual | Corroborated | 67.65 | 14.27 | 1.99 | 26.30 | 86.715466 |
| Gradual | Symmetric | 67.56 | 14.48 | 2.02 | 26.30 | 86.715653 |

Counts average the two directions of drift. The last column takes the
lower of the two pooled V F1 scores. All 149 records received at least
two primary queries. Symmetric averaged 496.17 and 496.51 reads for
abrupt and gradual drift respectively. Every draw respected the 499
combined cap and the individual cohort ceilings.

Compared with Screened, Symmetric reduced additional false F by 17.4%
for abrupt and 9.7% for gradual drift. Correct V calls changed in error
fell by 21.8% and 14.3%. For abrupt drift the paired mean differences
were −3.39 false F (Monte Carlo standard error 0.15), −0.67 incorrect
V changes (0.06) and +0.82 true F (0.12). The middle 95% of paired
V harm differences ran from −2.5 to +1. Individual trials can be worse.

### Sensitivity to the affected reviewer

Absolute differences between the two scenario means follow.

| Drift | Queue | False F gap | True F gap | V harm gap | Beneficiary gap |
|---|---|---:|---:|---:|---:|
| Abrupt | Screened | 0.922 | 0.730 | 0.090 | 0.473 |
| Abrupt | Corroborated | 1.855 | 1.707 | 0.223 | 0.473 |
| Abrupt | Symmetric | 0.289 | 0.289 | 0.086 | 0.098 |
| Gradual | Screened | 0.488 | 0.227 | 0.078 | 0.359 |
| Gradual | Corroborated | 1.449 | 1.754 | 0.090 | 0.273 |
| Gradual | Symmetric | 0.066 | 0.230 | 0.059 | 0.000 |

Seeded tie breaking traded some average F yield and precision for smaller
differences between roles relative to Corroborated. The mean absolute
within-draw difference in V harm also fell versus Screened (1.457 to
1.359 abrupt and 1.117 to 1.020 gradual). Other within-draw measures
were mixed. For gradual drift, the mean absolute within-draw false F
gap rose from 2.832 to 3.051 even though the gap between means fell.

### Scope of class protection

Pooled V F1 differences versus Screened ranged from zero to +0.000417
percentage points in the final run. The largest pooled V precision
decrease was 0.000304 percentage points when A declined gradually.
In trimmed NSRDB, V F1 fell by 0.2421 percentage points with abrupt
B drift. Smaller declines also occurred on other cohorts. SVDB showed
no V F1 decrease across the nine scenarios. These comparisons use the earlier
queue as the reference.

With perfect answers both methods used 492 reads, recovered 84 F and
helped 30 records. With stable moderate errors, true F changed from
71.77 to 71.75 and false F from 7.42 to 7.33. Reversing specialties
reduced true F from 72.41 to 71.75, despite lower false F and a small
increase in beneficiary count. Under gradual A drift coverage fell from
26.34 to 26.30. Gains in other scenarios cannot ensure protection of
the same individuals.

## Primary result and ablations

The [primary archive](results/rw-summary.json) includes cohort means,
pooled metrics, paired comparisons, reviewer exposure and sensitivity
to which reader deteriorates. The new primary policy did not meet all
objectives. In stream 14, under equally weighted abrupt changes, it
lowered harm to V from 3.25 to 2.89 and false F from 19.76 to 19.21.
However, true F fell from 64.28 to 63.92 and mean V F1 fell from
86.714419% to 86.714282%. Fewer incorrect changes alone do not ensure
higher V F1. Retaining an erroneous original V can lower precision.

| Stream 14, abrupt | True F | False F | Correct V changed | Worse V F1 (%) | Gap in V F1 (pp) |
|---|---:|---:|---:|---:|---:|
| Screened | 64.28 | 19.76 | 3.25 | 86.714183 | 0.000473 |
| Robust | 63.92 | 19.21 | 2.89 | 86.713995 | 0.000575 |
| No DRO | 65.10 | 15.31 | 2.32 | 86.713832 | 0.001750 |
| No new limits | 64.04 | 20.46 | 3.38 | 86.714123 | 0.000421 |
| Fixed weights | 63.06 | 21.38 | 3.14 | 86.713790 | 0.000629 |

Removing the ambiguity term yielded fewer false F but greater
sensitivity to reviewer identity. The class limits reduced V harm
relative to the no-limits variant. When reviewer specialties reversed,
the fixed-weight variant outperformed the primary policy on both true
and false F. This motivated pooling the historical rates during
allocation and checking the role of the original class.

On the two subsequent error streams Corroborated had higher mean V F1
than Screened for both drift shapes. But in stream 16 the mean over
directions hid a drop of 0.000173 percentage points when only B
deteriorated gradually. Under that scenario true F fell from 66.96 to
66.32 while false F fell from 16.41 to 15.06. The final tie experiment
checks for dependence on alphabetical order.

## Protocol and evidence

[Commit acc1e1e](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/acc1e1e)
fixed the allocation method, [development cutoffs and replay settings](results/rw-frozen.json)
before evaluation. Reuse the eight training-disjoint cohorts and the
[reader drift simulator](reviewer_drift.md). No new clinical observations,
real reader audits or new patients were available. Identifiers cannot
be linked globally. European ST-T and Leipzig are enriched for F.

Run 256 paired simulations for each of nine scenarios on each of two
random streams. Stream 13 checks the previous Screened archive for all
eight existing scenarios. Stream 14 generates new simulated reader errors.
All policies use the same draws by record, peak and stage. Replies affect
later proposals. Only the simulator and scorer see reference labels.
Each first or second read consumes a slot from its cohort budget.
The eight caps sum to 499. Report records with at least one correct
additional F separately from records receiving two primary queries.

The stable scenario has a 10% miss rate and 2% false-call rate. For
abrupt drift one reader changes to 25% and 14% after 35% of the cohort
budget. For gradual drift interpolate toward the same rates starting
at 20% of slots. Run each with A and B affected in turn. We average
these two cases equally, also reporting the worse outcome and absolute
gap. Equal weighting is an analytic convention. Actual reviewer drift
frequencies are unknown. The archive distinguishes the gap between means
from the average absolute gap within paired runs. These quantities need
not agree. It also tracks both readers degrading, reversal of specialties,
correlated replies and perfect replies.

Class harm counts previously correct calls changed incorrectly. The
reported class precision, recall and F1 use confusion matrices pooled
over recordings and draws. V in the dependency tables is pooled V F1.
For each metric the worse direction is defined independently. Intervals
are 2.5th and 97.5th percentiles over paired simulated differences.
Monte Carlo errors quantify simulation variability conditional on these
recordings. They cannot establish clinical noninferiority.

## Adaptive reviewer weighting

Start from the [audited reader profiles and F prior](reviewer_consensus.md).
For each reviewer, compare the probability of the observed primary vote
under the audited profile with its probability under a stressed profile.
In the stressed profile sensitivity loses 20% of its value and the
false-call rate increases by 12.5% of its remaining headroom. Form a
discounted log likelihood ratio with factor 0.96, clipped to [−1.5, 5].
Convert to a drift score using prior odds of 1 to 9.

Only one vote per reader, recording and prior band updates the score.
A low prior (at most 0.2) needs an earlier non-F, non-Q response on
that recording. A high prior (at least 0.6) needs no such response.
Skip intermediate priors and Q. The score for the current vote is
computed before observing it. Future answers cannot revise that score.
Above 0.1, interpolate the reader's likelihoods toward the stressed
profile for Bayesian vote aggregation. The drift score is a proxy for
unexpected responses and may reflect case mix or prior error.

## Distributionally robust allocation

Let x be a vector of target reader shares, b the audited expected cost,
d the additional cost if stressed and q the drift scores. Costs combine
misses and false F with twice the false-call cost on original V. The
nominal distribution gives each reader marginal stress probability q.
Allow 18% contamination by any distribution that stresses one reader.
The exact worst-case objective under this model is

```text
minimize   sum_i x_i [b_i + (1 − radius) q_i d_i] + radius max_i (x_i d_i)
subject to x_i ≥ 0 and sum_i x_i = 1
```

For a maximum exposure z, fill in order of increasing linear cost up
to z/d for each reader. The optimum occurs at a breakpoint where the
first k readers exactly fill the simplex. The solver checks every such
prefix. Tests compare it with a separate linear program on panels of
two, three and seven. After optimization, mix 16% uniform allocation
to retain exploration. Use deterministic weighted round robin with a
separate running deficit per original class. The guarantee about the
objective applies to the fractional solution before this mixing and
rounding. It is not a bound on patient risk. In the primary policy,
reader pseudonyms break ties, so the mirrored simulations remain important.

## Class-conditional decisions

Fit logistic priors out of fold over 204 Economy proposals from 54
development patients using the existing four patient partitions.
For each original class, calculate the lower F posterior after a
hypothetical positive reply with the smoothed moderate audit rates.
Choose the largest cutoff in steps of 0.05 retaining every development
F, capped at 0.60 for N and 0.70 for V. This gave 0.45 for N (20 true
F) and 0.65 for V (16 true F). The small sample and adaptive queue
preclude a population risk guarantee.

After primary acquisition, a lone positive with at least two other
non-F, non-Q replies on the record needs corroboration below its
class cutoff. Without a remaining slot or agreement it cannot change
the original class. Other weak positives may also receive a second
opinion. A required confirmation is ranked by expected benefit over
retaining the original class. A discretionary review is ranked by the
expected benefit of verifying a proposed F. The second reviewer must
differ. A V split cannot become F, negative V is never reopened, and
S is ineligible. Two explicit positives require a lower posterior of
at least 0.5. A discretionary split outside V requires an explicit F
and a lower posterior of at least 0.75. Primary history remains fixed
when deferred votes arrive.

The fixed_weights ablation assigns equal shares but still adjusts vote
evidence. The no_dro ablation sets the ambiguity radius to zero. The
no_limits ablation removes the new isolated-positive thresholds but
retains the V disagreement safeguard and the higher false-call cost.


## Additional experiments and reproduction

After seeing the primary results, we tried two changes together. For
allocation only, use the mean of the audited rates within the current
stratum across readers. Each vote still uses its own reader's audited
rates and evidence. Use ambiguity radius 0.04 and carry running credit
across class boundaries. This is Pooled. Corroborated additionally uses
the development cutoff only if another beat in that recording has the
same original class and a matching primary answer. Without this support
it uses 0.50 on V and zero on N for the isolated-positive check. Other
beats on a recording can share errors and are not independent confirmations.

[Exploratory results](results/rw-challenge.json) compare these modes
with Screened on streams 15 and 16, each with 256 paired runs per
scenario. The primary-to-Pooled difference combines changes in radius,
audited rates and scheduling, so it cannot identify any single cause.
The comparison of Pooled and Corroborated isolates the new history
condition. Both use the same patients as the initial replay.

Run from the repository root with the archived derived graphs.

```sh
uv run --locked python -m scripts.rw_report
uv run --locked python -m scripts.rw_report --challenge
uv run --locked python -m scripts.rw_report --symmetry
uv run --locked python -m pytest -q tests/test_reviewer_weighting.py
```

To refit in a separate checkout, rebuild the
[development caches](bandit_review.md#reproduction-and-offline-batch-review)
and run `uv run --locked python -m scripts.rw_freeze`. The three report
commands support `--write` for intentional regeneration.

For offline experiments use the [CSV coordinator](reviewer_consensus.md#reproduction-and-optional-offline-research-queue)
with independent audit counts. The additional modes are robust, pooled,
corroborated and symmetric. The previous default remains adaptive.

```sh
uv run --locked --group deep python -m scripts.rc_review batch.csv --audit audit.csv --mode symmetric --tie-seed 42 --budget 50 --output first.csv
uv run --locked --group deep python -m scripts.rc_review batch.csv --audit audit.csv --mode symmetric --tie-seed 42 --budget 50 --answers answers.csv --output next.csv
```

Keep inputs, reader pseudonyms, mode, tie seed and budget fixed.
Choose the seed before inspecting any answers. The default is zero.
The coordinator output includes `lower_posterior` and three extra fields.
`target_share` is the fractional target for the assigned primary reader.
It is not a random logging probability. `drift_score` is the pre-vote
score. `needs_confirmation`
marks a required second read even if the remaining capacity was zero.
Only `request_read` indicates a pending request. All decisions stay pending
until the whole queue finishes. Protect identifying information and keep
operator files local. This workflow does not authenticate or blind readers.
