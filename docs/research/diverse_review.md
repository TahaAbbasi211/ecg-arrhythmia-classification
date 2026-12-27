# Diverse active review of fusion beats

On the six previous cohorts the development-selected policy performed
worse than [graph coverage](graph_review.md). After reviewing errors,
we tried a cross-class check and a longer queue for records with
repeated confirmations. The resulting exploratory policy found 51
additional F in 391 requests across 15 patients or records. Graph
coverage found 33 in 421 across 14. Most additional recoveries came
from concentrating extra reviews on three Long-Term ECG records.
We kept all new modes opt-in and left the automatic classifier unchanged.

## What was measured

A recovery is a previously missed reference F at a detected peak that
the simulated reviewer confirms as F. Each row counts all queries,
including Q and unmatched detections. No unrequested label is available
to the selector. Each patient counts once towards coverage if any F is
recovered. The table shows **recoveries / requests (patients helped)**.
The primary policy is Diverse. Capped and Outreach are exploratory.

| Source | Patients or records | Graph coverage | Diverse | Capped | Outreach |
|---|---:|---:|---:|---:|---:|
| SVDB | 78 | 9/253 (5) | 7/247 (3) | 9/206 (5) | 9/206 (5) |
| Strict MIT-BIH DS2 | 21 | 10/75 (4) | 9/79 (3) | 11/72 (4) | 11/72 (4) |
| Long-Term ECG | 7 | 9/29 (2) | 8/37 (2) | 11/30 (3) | 26/48 (3) |
| NSRDB trimmed | 2 | 3/9 (2) | 3/9 (2) | 3/9 (2) | 3/9 (2) |
| Long Term AF | 16 | 0/50 (0) | 0/63 (0) | 0/51 (0) | 0/51 (0) |
| SLPDB | 1 | 2/5 (1) | 0/4 (0) | 2/5 (1) | 2/5 (1) |
| Six prior cohorts | 125 | 33/421 (14) | 27/439 (10) | 36/373 (15) | 51/391 (15) |
| European ST-T | 14 | 15/47 (7) | 12/57 (5) | 14/50 (6) | 26/62 (6) |
| Leipzig | 10 | 15/47 (6) | 14/51 (7) | 9/37 (4) | 9/37 (4) |
| Two additional cohorts | 24 | 30/94 (13) | 26/108 (12) | 23/87 (10) | 35/99 (10) |

Requests do not measure clinical time. Zero additional false F and
preserved N, S and V precision, recall and F1 follow from the assumption
that the reviewer always supplies the reference answer and only verified
F changes a decision. A wrong F confirmation could harm these metrics.
None of these results validates autonomous correction.

### How much did ranking help?

* Outreach saved 47 requests on SVDB and recovered the same nine F
  across five patients. Across the six prior cohorts it saved 30 requests
  (7.1%). The paired 95% bootstrap intervals for the changes were −53 to
  −5 requests, +2 to +37 recoveries and 0 to +3 patients helped. Capped
  saved 48 requests (11.4%) with a recovery difference of +3 (−2 to +10).
  These are descriptive resamples after exploration. We sampled patients
  or records with replacement 2,000 times within each database, preserving
  the paired traces and database sizes. We cannot establish an increase
  in coverage on future patients.
* In [Long-Term ECG](https://physionet.org/content/ltdb/1.0.0/), the
  automatic baseline found 501 of 2,908 F. Simulated recall reached
  17.54% with graph coverage and 18.12% with Outreach. The 26 additional
  hits were split 11, 9 and 6 across 14134, 14157 and 15814. Stopping
  at six requests per patient reduced this to 5, 3 and 3. Thus 15 of
  the 26 recoveries depended on extending the cap beyond six.
* For each patient, truncate both queues to the shorter observed length.
  With the same 29 requests in Long-Term ECG, graph coverage found 9
  and Outreach found 10 across two versus three patients. Across all six
  prior groups the matched counts were 33 versus 34 in 359 requests per
  policy. This is a retrospective diagnostic because the shorter length
  itself depends on the answers. It separates early ranking performance
  from the larger gain through reallocating reviews.
* Removing the cross-class check reduced Outreach to 42/370 in 14 patients
  and lost all nine recoveries on 14157. Removing the facility gain gave
  51/392 in 15 patients. Independent tier priors gave 51/391 in 15.
  For the frozen primary policy, removing the hierarchy actually improved
  recoveries from 27 to 31 and coverage from 10 to 13 with 11 extra
  requests. The evidence does not establish a general benefit from the
  hierarchy or the facility term.

## Additional patients with reference F

The two additional groups were absent from the previous graph study
and from policy fitting. Both appeared in earlier project research,
including [calibration and validation](conformal_review.md). Neither is
a project-naive cohort. We cannot check shared identities across sources.
Selecting full records by F presence prevents estimating population yield.

* We scanned all 90 [European ST-T](https://physionet.org/content/edb/1.0.0/)
  records, grouped by the published subject links. Fourteen separate
  patients had 354 uppercase [F annotations](https://www.physionet.org/physiobank/database/edb/annotations.shtml).
  The full two-lead recordings were scored in hourly blocks under one
  patient budget. Outreach found 22 of its 26 hits on e0605 and e0614.
  It lost the sole hit on e0411. With 43 matched requests the comparison
  was 14 versus 13. The gain in total recovery hides reduced breadth.
* The [Leipzig Heart Center database](https://physionet.org/content/leipzig-heart-center-ecg/1.0.0/)
  (Klehs et al., 2025, [DOI](https://doi.org/10.13026/7a4j-vn37),
  PhysioNet, ODC-By 1.0) provides expert labels. We included all ten
  patients with 160 uppercase F from the [39-patient inventory](../../configs/conformal-leipzig.json).
  We used full leads II and V1 at 977 Hz, with the original project
  mapping for paced beats, lowercase f, X and b. Both sources use the
  same 360 Hz detector and one-to-one matching within 100 ms. We did
  not obtain new clinical adjudications.
* On Leipzig, Diverse reached one more patient than graph coverage
  with one fewer hit and four more requests. Removing the facility
  gain lost three hits and the additional patient. Outreach missed
  six recoveries relative to coverage. With the same 37 requests,
  graph coverage found 10 across five patients and Outreach found
  nine across four. Removing its cross-class check gave ten hits
  in 40 requests across five patients.
* Across the 24 additional patients Outreach spent five extra requests
  for five more F but reached three fewer patients. The corresponding
  paired 95% intervals were −13 to +28 requests, −11 to +24 recoveries
  and −6 to 0 patients. Capped reduced workload but also missed seven
  recoveries. No new policy achieved the joint objectives in these
  additional cohorts. Retain the previous comparator for future
  validation. A further patient-independent study needs previously
  unused records with adjudicated F labels.

## Selection and implementation

[Commit 8020aff](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/8020aff)
fixed the primary policy and budget comparisons before scoring. The
[final development grid](results/ds-frozen.json) used 168 combinations
after preliminary development runs. It reused out-of-fold graph candidates
from 54 MIT-BIH DS1 and INCART patients. Each of four patient folds used
a prior fitted on the other three. Select by patients helped, then hits
outside the largest contributor, total hits and fewer requests under an
average of 3.5 requests. Diverse found 28 F in 189 requests across ten
development patients. We refit only the prior on all development patients.

1. For a candidate set S, facility location sums the maximum similarity
   provided by any member of S for each target. Targets are graph nodes,
   parent classes and four equal bins of detection index through the
   last candidate. Use six directed morphology affinities and unit
   self-similarity, weighted by 1 for seed targets and 0.25 for neighbours.
   A class match adds 1.25, a bin match adds 0.5. Greedy marginal gain
   decreases as targets are covered. Divide by the largest initial gain
   or one, whichever is larger. Only this coverage term is submodular.
2. Fit an empirical Bayesian mixture across patients. A latent patient
   type multiplies the four teacher-rank tiers' odds by 0.025, 0.25, 1,
   4 or 16. The tier priors use the earlier patient-balanced means
   and beta concentration six. Integrate each tier's Bernoulli likelihood
   over its beta prior and multiply across tiers. Fit mixture weights
   by 60 expectation-maximization updates with 0.5 extra count per type.
   Each requested non-Q reply updates that patient's mixture weights
   and tier posterior. These are selection scores under dependent and
   selectively sampled observations. No clinical risk bound is claimed.
3. Diverse combines the earlier seed ranking, 0.2 times normalized gain,
   1.5 times posterior mean and one-hop graph evidence. The first two
   queries are unrestricted among seeds. Later checks use the 0.025
   posterior floor except for referrals and promoted neighbours. After
   three, allow graph-supported checks and up to two referral or contested
   checks. The patient cap is six. Lean limits initial exploration and
   caps at five. Broad allows four initial checks without a posterior
   floor. Extended allows twelve requests with at least three F needed
   after eight. Adaptive reserves extension for a last candidate index
   of at least 10,000 and requires two F by six.
4. After inspecting previous-cohort and European results, we fixed
   [Outreach and Capped](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/daefd8c)
   before scoring Leipzig. Stop after two checks without a referral,
   hit or N/V conflict. When both answers are the same N or V, prioritize
   the opposite predicted class with teacher score at least 0.2, using
   disagreement, marginal gain and patient probability. Use the earlier
   graph risk filter and up to two contested checks following conflict.
   Capped stops by six. Outreach permits up to twelve on long records,
   with three confirmations required for requests beyond eight. The
   10,000 cutoff uses detection index as a proxy for duration.

## Reproduction

[Detailed results](results/ds-summary.json) include request order, protected
metrics, controls and equal-length comparisons. [Stratified totals](results/ds-totals.json)
give paired differences and percentile bounds in the order requests,
additional F and patients helped. Replay uses derived graphs and labels.
No raw ECG is included.

```sh
uv run --locked python -m scripts.ds_report
uv run --locked python -m pytest -q tests/test_diverse_review.py
```

For regeneration prepare the [parent study](graph_review.md#reproduction-and-offline-review)
and the pinned EDB files in a separate checkout. The Leipzig download
verifies the full F-positive signals against the existing SHA-256 manifest.

```sh
uv run --locked python -m scripts.ds_freeze
uv run --locked --group deep python -m scripts.ds_external download
uv run --locked --group deep python -m scripts.ds_external edb
uv run --locked --group deep python -m scripts.ds_external leipzig
uv run --locked python -m scripts.ds_report --write
```

Choose diverse, diverse-lean, diverse-adaptive, diverse-capped or
diverse-outreach with the [one-patient CSV workflow](graph_review.md#reproduction-and-offline-review).
The default remains active. Keep the same input in mV, mode, leads,
sampling rate and full ordered answer history. Only the next requested
peak may be answered. Stop when no request remains.

```sh
uv run --locked --group deep python -m scripts.dc_review input.csv --column a --second-column b --fs 128 --mode diverse-outreach --output first.csv
uv run --locked --group deep python -m scripts.dc_review input.csv --column a --second-column b --fs 128 --mode diverse-outreach --answers answers.csv --output next.csv
```
