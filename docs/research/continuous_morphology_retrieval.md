# Continuous morphology scoring and adaptive prototype retrieval

The primary research policy corrected **50 of 88** known V-to-S errors
in three design recordings. Both independent comparisons scored every
remaining V-to-S error, but **neither demonstrated automatic recovery**
on new patients. No change was made to production or mobile assets.

| Design patient | Previous V called S | Scored | Primary corrections | Strict corrections | Remaining after primary |
| --- | ---: | ---: | ---: | ---: | ---: |
| p06187 | 36 | 36 | 25 | 23 | 11 |
| p01278 | 33 | 31 | 11 | 4 | 22 |
| p08734 | 19 | 19 | 14 | 11 | 5 |
| Total | 88 | 86 | 50 | 38 | 38 |

The three patients belonged to the preceding study's confirmation
sample. They influenced feature design, margin choices and calibration
here. Two p01278 calls lacked valid features. All 50 changes matched V
at both ±100 and ±150 ms.

## What changed

The comparator is the [revised adaptive candidate rule](adaptive_ventricular_candidates.md).
The [native cache](../../scripts/cmr_cache.py) keeps the entire peak
timeline. Only remaining S predictions may move to V. An abstention
leaves the baseline label in place.

The [retrieval step](../../src/cmr_features.py) builds three banks
inside each recording from predicted N, predicted V and other residual
S calls. No reference labels enter the banks. The query is always
excluded. Filter the lead, align each window to the central extremum
and compare the centered QRS, slope, whole segment and following wave.
The morphology similarity weights are 0.40, 0.18, 0.27 and 0.15.
A separate amplitude similarity has weight 0.16. Timing contributes
0.06 to 0.18 according to how many matches exist near the query's
preceding and following RR ratios. The remaining weight goes to
morphology. Keep at most nine neighbors within 0.10 of the best
affinity and weight them exponentially by relative affinity. Each
prototype supplies waveform correlations, support, timing agreement
and dispersion. A close upstream match can itself be mislabeled.

The [continuous verifier](../../src/cmr.py) uses a smooth minimum
of standardized measurements. For margins m it computes
`−log(mean(exp(−clip(m, −12, 5))))`. It scores four routes.

* Concordant beats have matching ventricular and peer templates.
  This covers the previous gap between the QRS correlation limits
  of 0.90 and 0.925 in p06187.
* Early beats emphasize coupling, derivative-energy width and the
  preceding waveform. This allows an atypical following beat as in p01278.
* Attenuated beats use relative amplitude, energy and similarity to
  other residual calls when timing-matched V evidence is sparse.
  This accounted for the 14 changes in p08734.
* Distinct beats separate the V and N affinities and check the
  surrounding rhythm. They can differ substantially from the normal QRS.

Invalid features, missing N or V support, high noise and extreme
coupling ratios still preclude changes. The uncertainty deduction
increases with noise, variation of local RR, limited V support and
dispersion of V similarities. The entire pipeline uses future
samples and is intended for offline research.

## Calibration and failure modes

For each route the [calibration procedure](../../scripts/cmr_freeze.py)
starts with the maximum uncertainty-adjusted control score, rounds
up to a hundredth and adds 0.02. Controls include every eligible
call without V at both tolerances, including Q and unmatched calls.
The resulting limits are 1.01, 0.47, 0.59 and 0.82 respectively.
The largest margin above these limits feeds an isotonic regression.
Each patient has equal total weight among their eligible beats. A
change needs a positive margin and calibrated confidence of at least
0.90. This confidence estimates confirmation of V in this selected
population. Its upper plateau reaches one on development data and
does not establish certainty or a bound on future error.

[Commit b82ed54](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/b82ed54)
fixed the [initial model](results/cmr-frozen.json) and
[64 additional IDs](../../configs/cmr.json). In a five-fold
[calibration check](results/cmr-diagnostics.json), the limits and
isotonic regression were refit with each patient held out once.
The underlying score design was shared. This check is internal.
It recovered 65 V and changed one true S in p07991, one N in p07799
and one unscored Q in p08868. The pooled Brier score was 0.1073.
Reducing QRS correlation by 0.02 in the fitted development model
changed four true S and one unscored call in addition to 67 V.

[Commit 2bf8c24](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/2bf8c24)
added a [strict arm](../../src/cmr_strict.py) requiring a margin
above 0.08 after the internal failures. This arm was fixed before
inspecting the 64-patient outcomes. It retained 52 corrections across
seven development patients versus 65 across eight with the primary
rule. It did not increase independent coverage.

## Patient-disjoint comparisons

The first evaluation used 32 mixed recordings, 24 additional recordings
ranked by short-long ventricular burden and eight V-free S controls.
The replication used 12, 20 and four respectively. Both used
previously screened Icentia s00 files. Selection used aggregate class
counts and excluded earlier native patients and upstream donor lists.
Patient IDs and waveform hashes were checked across the three groups.
These enriched samples cannot establish population prevalence.

| Primary rule at ±100 ms | Development | First comparison | Replication |
| --- | ---: | ---: | ---: |
| Patients | 374 | 64 | 36 |
| Remaining S predictions | 6,297 | 984 | 325 |
| Eligible for scoring | 5,938 | 955 | 295 |
| V called S at baseline | 1,003 | 74 | 11 |
| V errors eligible, previous → new | 254 → 997 | 3 → 74 | 5 → 11 |
| Patients with eligible V errors, previous → new | 27 → 70 | 2 → 3 | 1 → 5 |
| V recovered | 65 | 0 | 0 |
| Patients with corrections | 8 | 0 | 0 |
| Correct N | 1,497,703 | 238,815 | 132,146 |
| Correct S | 1,950 | 113 | 56 |
| S precision | 40.73% → 41.29% | 14.00% unchanged | 24.35% unchanged |
| V recall | 87.31% → 87.48% | 87.99% unchanged | 93.76% unchanged |
| Eligible-beat Brier score | 0.1040 | 0.0622 | 0.0352 |

Without the three targets, the primary rule corrected 15 of 915
development errors in five patients. The number of patients with at
least one correctly predicted V was unchanged in all three groups.
On the first 64, removing the uncertainty deduction and confidence
check would have recovered one V in p07645 and lost one correct S
in p08444. Keeping both checks preserved every prediction. Among
eligible beats mean confidence was 6.66% versus 7.75% confirmed V
on the first comparison and 8.71% versus 3.73% on replication.
The latter overestimation limits confidence transfer between cohorts.

## Supplementary morphology routes

[Commit 3953da8](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/3953da8)
recorded the initial comparison and fixed two [supplementary routes](../../src/cmr_extension.py)
and their [calibration](results/cmr-extension.json) before the
[36-patient replication](../../configs/cmr-replication.json).
The inverted route uses negative local QRS correlation with strong
V and peer affinity. The reduced-amplitude route considers lower
amplitude with increased relative derivative-energy width and a
stable neighboring waveform. Both retain the primary decisions.

After fitting the additions on the first 438 patients, the extended
arm recovered two more development beats in p00267. In the first
comparison it retrospectively recovered 12 of 68 in p02307 and
two of five in p07645. The single p03467 error remained. The 14
recoveries raised S precision from 14.00% to 14.25% and V recall
from 87.99% to 88.47%. These cases informed the revision.

The independent replication contained seven errors in p06695 and
one each in p06130, p06592, p06690 and p07232. The primary, strict
and extended policies all withheld every change. In particular,
no primary score reached the decision limit even before the
uncertainty deduction. Lowering just that penalty would recover
zero beats here. The next study should compare retrieval failures
with score failures in the 56 remaining p02307 cases and reserve
additional patients before selecting another threshold.

Neither tolerance showed any loss of N, S or V precision or recall
in the fitted comparisons. Independent abstention provides no
evidence of safety for accepted changes. F had no references and
remains unverified. The internal fold and sensitivity failures are
additional reasons to keep this research separate from deployment.

## Audit and reproduction

The [primary matrices](results/cmr-results.json), [patient table](results/cmr-patients.csv)
and [complete decision ledger](results/cmr-events.csv) cover the
first two groups. The [strict summary](results/cmr-strict.json) and
[strict patient table](results/cmr-strict-patients.csv) record the
buffered comparison. The [replication](results/cmr-replication.json)
includes all three arms. See its [primary calls](results/cmr-replication-events.csv),
the [additional corrections](results/cmr-added.csv) and
[extended patient table](results/cmr-extended-patients.csv).
Brier scores and raw decisions in the sensitivity and extension
summaries refer to the original four-route verifier. Raw counts use
N, S, V, F, Q and unmatched reference order.

The audit checks the previous matrices or rebuilds them on new
signals. It rematches changed timelines independently at both
tolerances. Missed and unresolved beats remain in recall denominators.
Unmatched beats outside reference coverage and Q are unscored.
Raw replay checks the [three design recordings](results/cmr-replay.json),
[first independent cases](results/cmr-replay-held.json) and
[additional decisions and replication cases](results/cmr-compare-replay.json).
The review command takes one named physical lead without annotations.

Start with the [preceding experiment](adaptive_ventricular_candidates.md)
and its native caches. To reproduce the sequence run the following.

```sh
uv run --locked --group deep python -m scripts.cmr_data
uv run --locked python -m scripts.cmr_cache
uv run --locked python -m scripts.cmr_freeze
uv run --locked python -m scripts.cmr_diagnostics
uv run --locked python -m scripts.cmr_report
uv run --locked python -m scripts.cmr_strict
uv run --locked --group deep python -m scripts.cmr_reserve
uv run --locked python -m scripts.cmr_extension
uv run --locked python -m scripts.cmr_replication
uv run --locked --group deep python -m scripts.cmr_replay
uv run --locked --group deep python -m scripts.cmr_replay --held
uv run --locked --group deep python -m scripts.cmr_compare_replay
uv run --locked python -m pytest -q tests/test_cmr.py tests/test_cmr_replication.py
uv run --locked --group deep python -m scripts.cmr_review lead.csv --lead ECG --fs 250 --patient icentia-p06187 --compare --output evidence.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
