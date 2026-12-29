# Ventricular recovery and patient balance in single-lead ECG

The research pipeline recovers missed ventricular beats and assigns
S or V to selected unclassified events. The baseline is the stable
[RR recovery policy](recovered_beat_classification.md). Production
inference is unchanged.

## Independent result for the refined rule

Five patients met the detector failure criterion in a new screen of
80 Icentia recordings enriched for both S and V. Only this last screen
tests the refinement on unused patients. At ±100 ms the added V route
extended the benefit from one patient to two compared with the first
capped rule. Compared with the baseline, a third patient gained their
first correct S. Both matching tolerances gave the same added class counts.

| Class | Reference beats | Correct before → after | Precision before → after | Recall before → after | Patients with a correct call before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| V | 215 | 0 → 58 | 0/1 → 58/60 (96.67%) | 0 → 26.98% | 0 → 2 |
| S | 141 | 22 → 23 | 100% → 100% | 15.60% → 16.31% | 2 → 3 |
| N | 21,384 | 6,511 → 6,511 | 100% → 100% | 30.45% → 30.45% | unchanged |

Of 60 new V calls, 58 were correct, one matched a previously missed N,
and one lacked a scorable label. The earlier unmatched V remained.
No existing N classification changed. The new S in p02261 replaced
an X. There were no additional unmatched peaks. Precision excludes
unscorable calls. No patient with defined baseline precision lost
precision. That comparison cannot assess patients with no earlier
predictions.

Patient dependence remains high. Of the 58 V gains, 55 came from
p02173 and three from p02260. Removing p02173 leaves 3/101 V recovered.
Removing p02261 eliminates all S gains. The 95% patient bootstrap
intervals for recall gain were 0–47.01 percentage points for V and
0–5.88 for S. Calibration on 16,313 scored proposals reduced S error
from 0.843% to 0.814% but increased V error from 0.225% to 0.280%.
These results support further testing across more patients. They do
not establish that calibration or patient weighting alone caused the
gains.

## Refined policy across all screens

All gains below compare with the stable RR baseline. The first three
rows measure development performance. Each cell for class gains gives
the number of additional correct calls and the number of patients
who benefited. The last column counts new calls with no class score.

| Screen | Patients | V gains / patients | S gains / patients | New scorable errors | Unscored V / S |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical | 41 | 475 / 10 | 51 / 12 | 0 | 17 / 2 |
| Enriched | 8 | 47 / 4 | 3 / 2 | 0 | 9 / 0 |
| Consecutive | 7 | 14 / 2 | 0 / 0 | 0 | 0 / 1 |
| Independent follow-up | 5 | 58 / 2 | 1 / 1 | 1 | 1 / 0 |

## Screens and policy changes

Commit `0832e53` fixed the models and the initial decision rules
before scoring new outcomes. All patient IDs and raw waveform hashes
were disjoint across the following screens. Selection used s00 only.
The reported samples include all selected patients with fewer than
ten raw detections per minute. Reference counts from unevaluated
recordings are excluded from all denominators.

* **Historical replay.** All 41 earlier recovery recordings informed
  development. The capped rule added 468 correct V and 59 correct S.
  Without the cap it added 1,052 correct V and 99 correct S with
  one additional incorrect V. Capping reduced the largest patient
  share of V gains from 37.1% to 20.5% and S gains from 64.6% to
  40.7%. The same nine patients gained V and the same 13 gained S.
  This reduces concentration by withholding calls and does not
  demonstrate better generalization.
* **[Enriched screen](../../configs/mvr.json).** Among 480 new IDs
  p01460–p01939, select the top 60 by V count and then the top 60
  remaining by S count. Break ties by ID. Eight met the detector
  criterion. The first rule added 36 correct V across three patients
  and three correct S across two. One gained their first correct S.
  The score-only comparison added 436 correct V but 57 incorrect V,
  and S precision fell from 100% to 62.75%. Calibrated scores alone
  did not control errors. V calibration error increased from 0.66%
  to 1.37% on this challenge, despite improving on calibration data.
* **[Consecutive screen](../../configs/mvr-consecutive.json).**
  Seven of 80 consecutive recordings, p01940–p02019, qualified.
  The first rule added 14 correct V, but a V in p02008 was labelled
  S. Precision for S fell from 83.33% to 71.43%. Commit `fe98507`
  preserves this failure. Neither of the first two independent
  samples reached the per-record caps, so capping did not reduce
  their dependence on individual patients.
* **[Follow-up screen](../../configs/mvr-repeat.json).** Commit
  `d13c610` fixed the follow-up policy before scoring the next
  challenge. Rank 360 further IDs p02020–p02379 by the smaller of
  their S and V counts, breaking ties by ID. Screen the first 80
  for detector failure. This targets recordings containing both
  classes. All three screens are conditional on detector failure
  and do not estimate population performance.

The follow-up requires S similarity to the nearest alternate shape
below 0.95. When the RR sum is within 0.05 of two cycles it also
requires an S score above 0.90. The p02008 error triggered the
timing veto. An additional V route permits at least two matching
shapes with stricter width, amplitude or polarity, slope and timing
checks. See the [refinement](../../src/mvr_consistency.py) and
[paired follow-up counts](results/mvr-followup.json). Both earlier
screens became development data for this refinement.

The four [INCART impulse controls](results/mvr-controls.json) include
134 F references. There were no new scorable decisions on these
controls and neither model classified any F correctly. Icentia has
no F references. The results demonstrate preservation of existing
calls only. They do not establish clinically useful F sensitivity.

## Why a new candidate set was needed

Across the 41 earlier failed recordings, 6,717 of 6,807 V references
had no matching event on the [RR recovery timeline](recovered_beat_classification.md)
at ±100 ms. Only 65 V examples reached the prior classification
stage. Relabelling the remaining X calls alone would have offered
little coverage. The new pass examines the cleaned detector grid
before filtering for similarity to a normal QRS.

* **Signal evidence.** Reuse the [robust normalization and artifact
  mask](robust_single_lead.md). Reject unsafe regions and weak local
  contrasts. Estimate RR ratios and compare each 300 ms complex with
  the recording's recurring shapes. Calculate energy-weighted temporal
  spread, maximum slope of the unit waveform, polarity and early and
  late energy. Compare spread and slope to regular predicted N beats.
  A second bank contains up to 256 V proposals unlike the dominant
  shape. A query never contributes to its own ventricular support.
* **Patient balance.** Use the prior 122 training and 60 calibration
  patient IDs with ordinary detector yield. Surrogate examples use
  the raw retained timeline, with the same waveform descriptors as
  rescues. Retain all S and V and sample up to 1,000 N and 1,000
  unmatched negatives per recording. Exclude Q from fitting. Weight
  each class inversely by patient-specific class size, with a floor
  of ten observations and mean weight one within each class. The
  largest share of positive training weight fell from 9.67% to 2.19%
  for V and 9.62% to 1.27% for S.
* **Class calibration.** Fit separate 75-stage binary histogram
  gradient boosting classifiers on 181,990 events. There were 11,077 V
  from 65 patients and 17,041 S from 95. Fit a separate logistic
  transform on 250,830 disjoint calibration events, balancing by
  patient with a 100-event floor. The two scores need not sum to one.
  On this calibration sample the ten-bin absolute calibration error
  fell from 0.316% to 0.217% for V and 0.463% to 0.315% for S.
  Performance on natural detection failures must be measured separately.
* **Decision rules.** Require at least 12 normal template anchors.
  V needs a preceding ratio below 0.79, a return above 1.17,
  combined timing within 0.18 of two cycles, stable adjacent intervals,
  a V proposal scoring above 0.68, at least 20 matching alternate
  shapes, low normal similarity, increased temporal spread and reduced
  slope. S needs agreement with a prior S proposal, close normal
  morphology, low V score and early timing. The [exact rules](../../src/mvr_policy.py)
  include stricter timing requirements for lower S scores. Competing
  S/V proposals abstain. Keep at most the highest scoring 96 V and
  24 S additions per record. These limits were chosen during replay
  to restrict concentration. They are experimental and can discard
  correct calls on high-burden recordings.
* **Protection.** Only a previously recovered X can change in place.
  A new event must be more than 300 ms from every old peak. Rematch
  independently at ±100 and ±150 ms and require identical N and F
  prediction columns for every recording. Q participates in matching
  without class credit. Unmatched peaks enter precision when bounded
  by annotations at most two seconds apart. All missed references
  count against recall. Intervals use 10,000 paired patient bootstrap
  draws and exclude draws without support for that class.

## Reproduction

Rebuild the previous studies' local RSN grids for the original 204
patients. Intermediate features, signals and audit files stay outside
Git. The [model](results/mvr-frozen.json), [summary](results/mvr-summary.json)
and [individual counts](results/mvr-records.json) are archived.

```sh
uv run --locked --group deep python -m scripts.mvr_data
uv run --locked --group deep python -m scripts.mvr_data --consecutive
uv run --locked python -m scripts.mvr_cache development
uv run --locked python -m scripts.mvr_train
uv run --locked --group deep python -m scripts.mvr_cache replay
uv run --locked python -m scripts.mvr_cache challenge
uv run --locked python -m scripts.mvr_cache consecutive
uv run --locked python -m scripts.mvr_report
uv run --locked --group deep python -m scripts.mvr_repeat
uv run --locked python -m scripts.mvr_followup
uv run --locked --group deep python -m scripts.mvr_controls
uv run --locked python -m pytest -q tests/test_mvr.py
uv run --locked --group deep python -m scripts.mvr_review lead.csv --lead ECG --fs 250 --patient icentia-p01754 --output audit.csv
```

The audit uses future context and reports peak positions at 360 Hz.
It repeats one physical lead for compatibility with the earlier
classifier. The default is the refined research policy. Use `--policy balanced`
for the first capped rule or `--policy morphology` for its uncapped calls.

Data credit goes to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
The source is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The model and counts are research derivatives. The separate controls
use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
