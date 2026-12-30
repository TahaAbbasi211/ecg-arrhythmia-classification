# Adaptive coupling and pre-QRS morphology clusters

The offline rescue policy withdrew 17 of the 81 remaining false S
calls on development record p02571. **64 false S remain.** All 91
correct S were retained. The gated calls became X (unresolved),
without moving peaks or crediting them as correct N classifications.
Seven more withdrawals on this record had no scorable class label.
The deployed classifier and mobile assets are unchanged.

## Independent evaluation

The [previous local policy](local_rhythm.md) is the baseline.
Commit `d4bae0b` froze the new policy and first selection before
independent scoring. Candidate pools exclude earlier waveform
participants and duplicate signal digests. All segments are Icentia11k
s00. Reference labels are used in sampling and evaluation only.

The first pool contained 1,001 unused segments in p05000–p06599.
Rank the S-positive and S-negative arms separately by the number
of early N annotations, choosing 64 per arm. Add the 48 remaining
records with the largest S counts. Break ties by ID. For sampling,
an early N has an incoming interval between 40% and 80% of a rolling
25-interval median followed by an interval above 98% of that median.
The sampling calculation uses N, S and V reference times. The
inference calculation uses detected peaks alone.

The second screen was added after seeing the concentration of gains
in the first sample. It used the same algorithm and ranked unused
p06600–p06999 records by early N count, taking 40 without S and
24 with S. Both screens retain only original detector failures
with fewer than ten peaks per minute. All metrics below refer to
this selected rescue population. Neither sample estimates population
prevalence or routine performance.

### First screen

Twenty of 176 records qualified, including 11 S-negative, seven
mixed and two high-S segments. The policy withdrew 44 scored errors,
all in S-negative p06373, and one unscored call in p06056. The nine
participants with S retained all 507 correct calls out of 926
references. The number of false S dropped from 369 to 325, giving
57.88% precision before and 60.94% after. In the 11 S-negative
segments alone, false S fell from 340 to 296. The mixed and high-S
arms retained 29 false positives between them.

The paired 95% bootstrap interval for the first precision gain was
0 to 8.18 percentage points. Omitting p06373 removed the entire
gain. The [first archive](results/acp-results.json) includes all
comparison variants. Timing alone removed 54 false calls and
preserved the same 507 correct S. Adding the cluster criterion
removed 45 errors and requiring matches on both sides removed 41.
See [patient counts](results/acp-patients.csv) and [individual
withdrawals](results/acp-events.csv).

### Replication and pooled results

Commit `0f264e0` records the second selection and the sensitivity
analysis. Fourteen of 64 segments qualified, ten without reference
S and four with S. The same rule withdrew six false positives in
p06697 and 11 in p06753. Both were S-negative. All 200 correct S
remained, although recall was only 6.65% on these detector failures.
The [replication archive](results/acp-replication.json) includes the
paired summaries, with [per-patient counts](results/acp-replication.csv)
and [event changes](results/acp-replication-events.csv).

| Full policy | First screen | Second screen | Both screens |
| --- | ---: | ---: | ---: |
| Participants | 20 | 14 | 34 |
| Scored false S before and after | 369 → 325 | 197 → 180 | 566 → 505 |
| S precision | 57.88% → 60.94% | 50.38% → 52.63% | 55.54% → 58.33% |
| Correct S / references, unchanged | 507/926 | 200/3,006 | 707/3,932 |
| Patients with correct S among those with S | 9/9 | 4/4 | 13/13 |
| Patients with fewer scored errors | 1 | 2 | 3 |
| Unscored S before and after | 86 → 85 | 21 → 21 | 107 → 106 |

The combined results describe two differently selected samples.
Both tolerances gave the same S results. The 61 fewer false S
represent a 10.78% reduction, with 17 fewer after excluding
p06373. Every scored withdrawal matched N. Across the 13 patients
with confirmed S, the full rule did not reduce any scored errors.
The paired precision gain intervals in percentage points were
0–4.31 for the second screen and 0–6.47 for the pooled sample.
These observations support a reduction in the tested S-negative
records. They do not establish a general reduction in mixed rhythms.

The timing-only comparison was stronger in both independent screens.
Across 34 patients it removed 151 scored errors while retaining
707 correct S, reaching 63.01% precision. The cluster check without
local support removed 68 errors, and requiring bilateral support
removed 54. The additional morphology constraints therefore cost
90 withdrawals relative to timing alone with no observed recall
benefit. The prespecified combined policy remains the primary
research result. A new evaluation should compare timing alone
against a rule that uses morphology to protect likely true S,
especially on patients with a mix of N and S errors.

## What changed on previously seen records

The 251 prior participants, including all former test records, were
development data for this experiment. Of 24,599 S references, 5,990
were correctly detected under every variant. The full policy
withdrew 68 scored errors across seven patients, all matched to N,
plus 12 unscored calls. Excluding p02571 left 51 fewer scored errors.
Coverage stayed at 144 of 181 participants with S.

| Development comparison | Scored false S | S precision | False S in p02571 |
| --- | ---: | ---: | ---: |
| Prior local policy | 763 | 88.70% | 81 |
| Timing only | 560 | 91.45% | 60 |
| Timing and cluster quality | 682 | 89.78% | 61 |
| Also require a matching anchor on each side | 702 | 89.51% | 66 |
| Full policy with local support on either side | 695 | 89.60% | 64 |

On p02571, S precision rose from 91/172 (52.91%) to 91/155
(58.71%). Recall stayed at 91/117. The adaptive thresholds were
explored on the development sample. An exploratory fixed cutoff
flagged 18 errors on this record. The frozen adaptive rule flagged
17. Timing alone removed more errors in development. The primary
policy requires local evidence from the signal before withdrawing a
prediction. Results for all variants are retained to measure the cost
of this constraint.

## How the offline decision works

1. Start from the previous rescue timeline and inspect only existing
   S. Retain dense ventricular patterns. Use the verified candidate
   peaks to estimate each incoming coupling interval relative to
   the 75th percentile of nearby intervals, excluding the interval
   under test. Use up to 8, 15 and 48 intervals on either side and
   separate preceding and following estimates. Require at least
   12 nearby intervals for the main measurement.
2. [Timing rules](../../src/acp_policy.py) flag three situations.
   A near-regular coupling interval can contradict apparent prematurity.
   In recordings with frequent interval excursions, the less premature
   tail is tested using the patient's median and median absolute
   deviation plus multiscale checks. In irregular recordings,
   both record-level and neighborhood scatter must be elevated
   with few nearby intervals matching the current coupling time.
3. [Morphology clustering](../../src/acp.py) uses regular, high-quality
   QRS anchors and excludes S queries. Filter at 2–18 Hz, center
   and normalize the segment about 240 to 70 ms before each peak.
   Fit one to four K-means groups per patient from at least 30 anchors.
   Compare each S with normalized coordinate-wise median templates.
   Require a cluster of at least 12 members, median similarity above
   0.80, candidate similarity above 0.70 and a relative waveform norm
   between 0.45 and 2.25. These windows are a P-wave proxy. T-wave
   overlap and absent P annotations limit interpretation.
4. Require at least three members of that cluster within 90 seconds
   on either side combined and at least one nearby anchor with direct
   correlation above 0.80. The bilateral comparison requires such an
   anchor on each side. Each S that passes both timing and morphology
   checks becomes X. Other decisions and times stay fixed.

## Verification

Match the full timeline one-to-one at ±100 and ±150 ms. Include
missed and unresolved beats in recall denominators. Count unmatched
S calls within annotated regions as false positives. The event audits
use Q for unscored and U for unmatched inside annotated regions.
Bootstrap intervals resample paired whole-patient records 10,000
times with seed 42. Precision differences use draws with nonzero
denominators before and after. The checks compare the N, V, F, missed and review columns and
reference totals for every patient. In particular p02833 retained
1,450 correct V and p03956 retained zero scored false S. Icentia
contains no reference F here. The four [INCART impulse controls](results/acp-controls.json)
had unchanged matrices with 19 unresolved and 115 missed F out
of 134. These results cannot demonstrate useful F performance.

In the [clustering sensitivity check](results/acp-stability.json),
regular anchors were split in time order into alternating subsets.
Clusters were fitted separately on each half while the timing
evidence was held fixed. On p02571, 13 of the original 17 scored
withdrawals were retained by both fits. On p06373, 40 of 44 were
retained. In the replication, both fits retained five of six in
p06697 and four of 11 in p06753. This is a within-record sensitivity check. The two halves
share a patient. The raw CSV replay matched all prior and final
decisions for p02571 (4,170 peaks) and p06373 (5,777 peaks).

Rebuild the [previous local caches](local_rhythm.md) before running
the study. The CSV audit requires one physical lead, uses the earlier
repeated-channel compatibility input and outputs peaks at 360 Hz.
It uses future context and requires a new output file. Raw signals
and local arrays stay outside version control.

```sh
uv run --locked --group deep python -m scripts.acp_data
uv run --locked python -m scripts.acp_cache
uv run --locked python -m scripts.acp_cache --held
uv run --locked python -m scripts.acp_report
uv run --locked python -m scripts.acp_stability
uv run --locked --group deep python -m scripts.acp_controls
uv run --locked --group deep python -m scripts.acp_repeat
uv run --locked python -m scripts.acp_replication
uv run --locked python -m pytest -q tests/test_acp.py tests/test_acp_replication.py
uv run --locked --group deep python -m scripts.acp_review lead.csv --lead ECG --fs 250 --patient icentia-p02571 --output audit.csv
```

Data credit goes to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
