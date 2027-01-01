# Hierarchical calibration and multiple patient morphology prototypes

**Research only.** The verifier corrected 23 of the 43 requested
V-to-S errors on three development patients. It made no changes on 54
new patients. None of their 56 V-to-S errors were recovered. There is
no independent evidence of increased automatic correction coverage.

| Development patient | Prior errors | Single prototype corrected | Multiple corrected | Remaining with multiple |
| --- | ---: | ---: | ---: | ---: |
| p02307 | 31 | 4 | 16 | 15 |
| p10356 | 7 | 4 | 4 | 3 |
| p00264 | 5 | 3 | 3 | 2 |
| Total | 43 | 11 | 23 | 20 |

The three records informed feature design and the choice of score
anchors. In particular, p10356 and p00264 were independent in the
[previous PIC experiment](polarity_invariant_prototypes.md) and are
development cases here. The other seven corrections came from p00267
(one), p08638 (two) and p08868 (four). All 30 matched a reference V at
both ±100 and ±150 ms. In p02307, 13 corrections came from alternating
episodes and three from inverted morphology. The broad route accounted
for all four changes in p10356. The rebound route accounted for all
three in p00264.

## Frozen comparison

[Commit 337e40b](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/337e40b)
fixed the [model and comparison](results/hbm-frozen.json) and
[patient reservation](../../configs/hbm.json) before testing the new
policy on held patients. The sample was enriched using existing s00
annotation counts. Selection ranked 28 mixed cases by the smaller of
the S and V counts, 22 more by V count and 10 V-free controls by S
count. Six of the 60 had fewer than ten detected peaks per minute
and were excluded from this native timeline comparison. This left
26 mixed cases, 20 further ventricular cases and eight controls. The pipeline
has no evaluation result for those six. This selection cannot estimate
population prevalence.

| Metric at ±100 ms | Development | Independent |
| --- | ---: | ---: |
| Patients | 534 | 54 |
| Residual S calls after PIC | 8,433 | 1,228 |
| Eligible calls | 5,968 | 944 |
| V called S before → after | 988 → 958 | 56 → 56 |
| Eligible errors | 830 | 21 |
| Patients helped | 6 | 0 |
| S precision | 34.693% → 34.854% | 31.398% unchanged |
| S recall | 64.566% unchanged | 60.560% unchanged |
| V precision | 62.712% → 62.730% | 44.786% unchanged |
| V recall | 88.198% → 88.267% | 51.565% unchanged |

Each arm preserved the peak grid. The [audit](../../scripts/hbm_report.py)
checked the previous patient confusion matrices, rematched each changed
timeline and included missed references in recall. Q and unmatched
calls outside reference coverage are unscored. No patient lost N, S or
V precision or recall at either tolerance under the primary policy.
F had zero references. The low independent V recall is a limitation of
the complete pipeline. This stage can only change existing S calls.
Production and mobile assets remain unchanged.

## How a call is verified

The [local matcher](../../src/hbm_features.py) builds separate banks
from predicted V and N in one recording. Residual S calls are excluded.
It combines aligned QRS, slope, longer waveform, tail, log amplitude
and normalized neighboring intervals. Each bank starts with one cluster.
The most dispersed cluster is split along its highest variance coordinate
until there are up to 12 median prototypes per class, with size and
variance stopping rules. The query gets the nearest Euclidean distance
to each class. The single-prototype comparison uses the same inputs
and recalibrates with one median per class.

The [four scores](../../src/hbm.py) cover alternating short-long
sequences, broader ventricular beats, short coupling following a long
interval and inverted local morphology. Only earlier predictions vote.
The full recording is required, including future beats. This procedure
is unsuitable for causal streaming.

[Calibration](../../src/hbm_calibration.py) counts a patient once at
each of 17 score cutoffs per route. Any accepted candidate without
confirmed V at both tolerances counts as a failure for that patient.
The pooled failure rate has a Beta(1,1) prior. Each route uses the
pooled posterior mean as the center of a beta prior with strength three.
The route posterior's 90th percentile adds 0.45 times its value to
the decision threshold. This empirical Bayes penalty is a development
heuristic. It provides no prospective risk guarantee or calibrated
probability for an individual beat.

The [training procedure](../../scripts/hbm_train.py) starts from
development-selected anchors of 0.50, 1.20, 0.60 and 0.60 in route
order. It finds each patient's maximum control score, excludes the two
largest maxima and adds 0.20 times the hyperbolic tangent of the
remaining 99th percentile to each anchor. At least 30 control patients
are required. The final base limits were 0.397, 1.335, 0.515 and 0.459.
A positive margin on any route after the risk penalty permits S to V.

## Sensitivity and remaining errors

Leaving out each development patient in turn moved the base limits by
at most 0.018 score units and the risk-adjusted cutoffs by at most
0.138. All 30 primary decisions were unchanged across these refits.
Removing the three target patients from calibration together also
preserved all 30 recoveries. These checks hold the design and anchors
fixed. They do not measure the effect of redesigning the features.
One patient still accounted for 16 of 30 recoveries. Excluding the three
targets from reporting left 7 of 945 errors recovered and patient-paired
bootstrap intervals including zero for both S precision and V recall.

| Route | Shift of untrimmed maximum | Base limit shift | Risk-adjusted shift |
| --- | ---: | ---: | ---: |
| Alternating | 0.1111 | 0.0005 | 0.1379 |
| Broad | 0.0163 | 0.0013 | 0.1057 |
| Rebound | 0.5576 | 0.0178 | 0.0748 |
| Inverted | 0.4124 | 0.0061 | 0.0926 |

These are maximum absolute shifts after leaving one patient out.
The first column measures how much the raw maximum control score
would move. The last column also includes variation in the Bayesian
penalty across score cutoffs. The base limit is less sensitive in
every route. The risk-adjusted result is mixed.

* One prototype per class recovered 16 V on five development patients.
  Multiple prototypes recovered 30 V on six. Neither arm changed an
  independent prediction.
* [Removing the risk penalty](results/hbm-diagnostics.json) while
  retaining the same base limits recovered 55 V in development, but
  also changed three correct S and two N previously called S to V.
  Independently, it changed one N and two unscored Q with no V recovery.
* Ten independent patients had residual errors. One beat lacked valid
  features or templates. A following interval ratio at or below 0.85
  excluded 32 more. Two others failed coupling criteria. All 21
  remaining V errors fell below the base thresholds. No missed V was
  attributable solely to the Bayesian penalty.
* p00980 accounted for 22 errors, p02249 for nine and p09782 for eight.
  Further experiments should examine short following intervals and
  adjacent beat alignment with a fresh independent cohort.

## Reproduction and audit trail

Rebuild the [PIC caches](polarity_invariant_prototypes.md) first.
Use the same development snapshot and the repository's locked environment.

```sh
uv run --locked --group deep python -m scripts.hbm_data
uv run --locked python -m scripts.hbm_cache
uv run --locked python -m scripts.hbm_train
uv run --locked python -m scripts.hbm_report
uv run --locked python -m scripts.hbm_diagnostics
uv run --locked --group deep python -m scripts.hbm_replay
uv run --locked python -m pytest -q tests/test_hbm.py
uv run --locked --group deep python -m scripts.hbm_review lead.csv --lead ECG --fs 250 --patient icentia-p02307 --output evidence.csv
```

The [results](results/hbm-results.json), [event ledger](results/hbm-events.csv)
and [patient table](results/hbm-patients.csv) retain both tolerances.
Counts follow N, S, V, F, Q and unmatched order. Scores for ineligible
calls cannot trigger a decision. [Waveform replay](results/hbm-replay.json)
reconstructs the comparator and verifier from the cached physical
lead without reference inputs for every changed patient and every
independent patient with residual V-to-S errors.

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
