# Can a V safeguard match both reviewer queues?

**No policy passed the joint patient-level check.** Keep the new rule
in offline research. Against Symmetric it retained the same true F and
reduced erroneous changes of correct V by 10.39% on the 149 earlier
records. It still lost V F1 against Screened in 129 of 1,269 comparable
record-scenario pairs. The new cohort added 23 such losses in 252
pairs. The production model, coordinator and default routing are unchanged.

## Independent record validation

We used the first 30 minutes from every remaining identifier in the
[PhysioNet Long Term AF Database v1.0.0](https://physionet.org/content/ltafdb/1.0.0/).
The [28-record manifest](../../configs/sp-ltafdb.json) excludes the
original LTAFDB records, both temporal cohorts and the 16 residual
controls. Record identifiers proxy for patients. Identifiers cannot
establish unique people across databases. The annotation inventory
was known from earlier work. These waveforms had not been used for
fitting or evaluation. Use the published reference annotations, with
no additional clinical adjudication.

The 14 hours contain 657 V references on 21 records and **no reference
F**. These data assess V and added false F. They provide no independent
estimate of F recall or evidence of preservation on new F-positive
patients. The [standard F code](https://physionet.org/static/lightwave/doc/annotations.html)
denotes ventricular and normal fusion. Lowercase f is excluded.

**The underlying V performance is poor.** The automatic research
comparator produced 7,302 V calls including 407 correct V and 5,894
detections without a matching beat. These extra calls count against
precision. V F1 after review was just 10.23% with both Symmetric and
the candidate. Lack of additional harm relative to this baseline is
insufficient for deployment. The main obstacle in these records is
upstream of F confirmation. On records 70, 42 and 71 the fast research
path reproduced the portable detector peaks and full comparator calls
for all 9,444 detections.

| New records | Reads | True F added | False F added | Correct V lost | V F1 (%) |
|---|---:|---:|---:|---:|---:|
| Screened | 85.032 | 0 | 2.760 | 0.04688 | 10.226713 |
| Symmetric | 84.712 | 0 | 2.324 | 0.04253 | 10.226759 |
| Group safe | 84.712 | 0 | 2.324 | 0.04253 | 10.226759 |
| Candidate | 84.712 | 0 | 2.324 | 0.04253 | 10.226759 |

The 15.82% reduction in added false F versus Screened was already
present with Symmetric. Neither veto changed the new cohort's outcomes.
The cap was 88, rounding up 28 times the earlier LTAFDB allowance
of 50 reads per 16 records. Each policy observes its own replies.
The candidate shares all requests and votes with Symmetric.

## Historical records with fresh simulated errors

The same 149 records contributed to earlier policy selection.
Stream 20 draws new reader errors and independent tie seeds. Each draw
uses common random numbers across the two routing policies and nine
stress scenarios. Counts are means across 256 draws and nine equally
weighted scenarios. The eight original ceilings still sum to 499.
Counts include repeated observations of the same ECG events.

| Policy | True F added | False F added | Records gaining F | Correct V lost | V F1 (%) |
|---|---:|---:|---:|---:|---:|
| Screened | 69.890 | 12.222 | 26.813 | 1.740 | 86.716324 |
| Symmetric | 70.048 | 11.009 | 26.911 | 1.449 | 86.716487 |
| Group safe | 70.048 | 10.914 | 26.911 | 1.355 | 86.716550 |
| Without the learned floor | 70.030 | 10.842 | 26.894 | 1.288 | 86.716606 |
| Candidate | 70.048 | 10.859 | 26.911 | 1.299 | 86.716588 |
| Exploratory transfer to Screened | 69.890 | 12.024 | 26.813 | 1.542 | 86.716456 |

The candidate prevented 347 erroneous V changes relative to Symmetric
and 129 relative to [Group safe](group_safety.md) across the 2,304
replays. Incremental gains were 61 in SVDB and 68 in MIT-BIH. No
paired record lost true F, coverage or a defined V metric against
Symmetric. N and S calls cannot change on this same queue. Against
Screened the candidate lost true F in 65 record-scenario pairs and
coverage in 49. These losses coexist with higher pooled mean yields.

| Cohort | V F1 losses vs Screened, Group safe | V F1 losses vs Screened, candidate | V F1 losses vs Symmetric, candidate | Worst V F1 change vs Screened (pp) |
|---|---:|---:|---:|---:|
| SVDB | 56 | 55 | 0 | 0.000000 |
| MIT-BIH | 16 | 15 | 0 | −0.000342 |
| Long-Term ECG | 15 | 15 | 0 | −0.000320 |
| NSRDB trimmed | 4 | 4 | 0 | −0.297865 |
| LTAFDB earlier | 11 | 11 | 0 | −0.000830 |
| SLPDB | 3 | 3 | 0 | −0.046509 |
| European ST-T | 12 | 12 | 0 | −0.000744 |
| Leipzig | 14 | 14 | 0 | −0.007688 |
| LTAFDB new | 23 | 23 | 0 | −0.000191 |

Loss counts use record by scenario estimates. The last column uses
each whole cohort's worst scenario. Each estimate pools event counts
across draws before computing F1. The worst record losses were 0.3422
percentage points on earlier records and 0.0756 on new records.
F1 fell against Screened in 13 of the original 72 whole-cohort scenarios
and three of the nine new ones. The pooled historical score across all
eight cohorts conceals these declines.

## Patient-level test

Commit `766374c` fixed the rule and test before scoring stream 20.
The endpoint is a **probability of deterioration under simulated
reviewer errors**. It is not a margin on the mean F1 score.
For each record and comparator, count one adverse draw if any of the
nine scenarios loses V precision, recall or F1, loses a true F or adds
a false F. Losing a defined metric also counts as harm. Use 1e-12
tolerance on ratios. Missing denominators disqualify the record from
full sign-off. Counting a draw once keeps correlated scenarios together.

Test the null of at least 5% adverse draws using a one-sided exact
binomial upper limit with family error 0.05 across 177 records and
two comparators. With zero losses in 256 independent draws, the
Bonferroni-adjusted upper limit is 3.404%. Require both an upper limit
below 5% and zero observed losses for strict acceptance. The 5% margin
is a research assumption with no clinical validation. Intervals describe
Monte Carlo variation conditional on these recordings and the simulator.

| Cohort | Complete V support | Strict vs Symmetric | Strict vs Screened | Strict vs both |
|---|---:|---:|---:|---:|
| Earlier 149 | 127 | 127 | 1 | 1 |
| New 28 | 20 | 20 | 0 | 0 |

An individual adverse draw in any V metric occurred versus Screened
on 76 earlier and 11 new records. The joint endpoint is stricter
because it also counts F losses and extra false F. The holdout has no
true F, so its F component can only measure false positives.

## Counterfactual risk and limits of a veto

1. Estimate probabilities for V, F and other among original V nodes
   using a patient-balanced multinomial model on 1,701 non-Q examples
   from the development graphs. The features include raw and adapted
   neighbourhood support, seed scores and their interactions.
2. Keep the existing Group safe safeguards. For an isolated primary F
   on an original V, without a second vote, multiply F odds by a stress
   factor and renormalize. The estimated cost of accepting F is the
   posterior V probability. The cost of retaining V is twice the F
   probability plus the probability of other. This intentionally
   assigns the cost of other to retaining V. It is a model-based
   decision score with assumed costs. No propensity or randomized
   human-reader data are available.
3. On earlier streams 17–19, set the floor just above the largest
   estimated gain on any non-V eligible beat, with a minimum of 1e-8.
   Select the model and odds factor that protect the most correct V
   changes where Screened did not change that beat. Break ties by
   total protection and then larger F odds. The chosen C was 10,
   factor 20 and floor 0.251831. Only a strictly larger gain vetoes
   the proposed change. Screened votes and reference labels are
   unavailable to the candidate at inference.
4. We also transferred the same rule to Screened after observing the
   joint failure. It preserved that queue's F yield but lost V F1
   versus Symmetric in 195 earlier and 19 new record-scenario pairs.
   For a diagnostic upper bound, use truth only after replay to retain
   every correct original V and accept all proposed removals of false
   V. Even this ideal veto on Symmetric leaves 74 earlier and 16 new
   V F1 losses against Screened. It cannot recover missing proposals.
   The corresponding counts in the other direction are 42 and 10.
   This bound applies only to vetoes on a fixed queue.

## Reproduction

[Model and protocol](results/sp-frozen.json) · [Results and bounds](results/sp-summary.json)
· [Record totals and simultaneous tests](results/sp-records.json)
· [Holdout metadata](results/sp-ltafdb.json)

From the repository root, regenerate the paired reader traces and
results with the included derived graphs.

```sh
uv run --locked python -m scripts.sp_trace --workers 4
uv run --locked python -m scripts.sp_report
uv run --locked python -m pytest -q tests/test_safe_improvement.py
```

The report command rewrites both output files. The archive follows the
[previous record layout](group_safety.md#audit-and-reproduction). Tests
are arrays indexed by the same cohort record order. To rebuild inputs
in a separate checkout run `scripts.sp_fetch` followed by
`scripts.sp_external` with the deep dependencies. The source manifest
pins header, annotation and downloaded prefix checksums. Raw data and
review histories stay local. For refitting, rebuild the development
caches and all three previous history streams as in the previous study,
then run `scripts.sp_freeze`. The selection uses verified earlier
histories. Archive hashes can change with dependencies and numerical
precision.
