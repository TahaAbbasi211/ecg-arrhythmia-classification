# Patient-adaptive pauses and low-amplitude morphology verification

The [previous stage](isolated_beat_verification.md) left 21 ventricular
beats called S on p04608 and 12 on four non-sparse recordings. This
stage recovered **8 of 21** and **7 of 12**. All 15 changes matched V
at both ±100 and ±150 ms. No peaks were added or moved.

## Development cases

| Patient | V called S before | After | Confirmed changes |
| --- | ---: | ---: | ---: |
| p04608 | 21 | 13 | 8 |
| p07908 | 4 | 0 | 4 |
| p10432 | 4 | 1 | 3 |
| p01773 | 3 | 3 | 0 |
| p10400 | 1 | 1 | 0 |

All five patients informed development. The last four were in the
previous transfer experiment. Their later segments use the native
timeline. The p04608 recording uses the sparse recovery pipeline.
The earlier unscored change on p01773 remains in both comparators.
Only incremental changes are credited here.

## Decision procedure

1. Reuse the frozen timelines and retrieval archive. Start from calls
   still labeled S. Match proposals within seven 360 Hz samples. For
   timing only, use the nearest proposal on each side at least 130
   samples away. This skips short secondary deflections. Require
   valid, high-quality candidates. Compare normalized QRS shape,
   slope and a longer window including the post-QRS waveform.
2. Use up to 96 nearby regular N proposals for normal amplitude,
   morphology and RR. Exclude the query. Among other V proposals with
   similar coupling, rank by shape and coupling without using the
   query's pause. Fit up to 24 neighbors. Subtract 1.5 times the larger
   of the pause median absolute deviation and 3% of normal RR from the
   median pause. Clip the result to 0.95–1.35 times normal RR.
3. Compute local reliability from the smoothed V fraction among timing
   peers, scaled down when fewer than 20 template neighbors are
   available. Reuse the cross-patient V margin, clipped to ±0.5. A
   missing original descriptor contributes zero margin. Require at
   least eight neighbors for every decision.
4. For large complexes with an upstream V proposal, compare the pause
   with the patient threshold and add morphology, reliability and
   retrieval terms. For faint complexes with positive normal correlation,
   require amplitude between 35% and 85% of the local median, consistent
   shape and slope, two flanking normal calls, and no closely matching
   normal peer. Square local reliability and reduce the weight of the
   retrieval margin as local agreement rises. For opposite-polarity
   complexes require negative short and long normal correlation,
   positive V matches, an upstream S proposal and positive retrieval
   margin. Preserve the old call when no route clears its limit.
5. [Score limits](results/apv-frozen.json) use a route-specific floor
   or the largest negative development score rounded up to 0.001 plus
   0.020, whichever is larger. Include every candidate lacking V at
   either tolerance as a negative, including unscored calls. These
   scores have no probability interpretation.

The pause, faint and opposite-polarity routes had 21, 10 and three
eligible examples from one, three and one patients. The corresponding
negative counts were eight, four and **zero**. Limits were 1.242, 1.784
and 1.000. The opposite-polarity route relies entirely on its design
floor. No statistical safety guarantee follows from these counts.

[Commit 5904c5b](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/5904c5b)
froze the rules, calibration and patient selection code before
independent scoring. Native baseline features were cached separately
from reference matching.

## Paired development comparison

The sparse cohort includes the preceding 523 development and
23 evaluation patients. The native cohort contains the 12 later
recordings tested previously. Patient p05315 appears in both cohorts
with no residual S calls. We report the cohorts separately. The
calibration input contained 13,040 sparse and 187 native S calls.

| Metric at ±100 ms | Sparse previous | Sparse adaptive | Native previous | Native adaptive |
| --- | ---: | ---: | ---: | ---: |
| V called S | 72 | 64 | 12 | 5 |
| S precision | 88.41% | 88.47% | 68.38% | 72.09% |
| S recall | 10,127/43,800 | 10,127/43,800 | 93/187 | 93/187 |
| N recall | 250,438/2,050,775 | 250,438/2,050,775 | 41,409/42,811 | 41,409/42,811 |
| V recall | 6,992/54,753 | 7,000/54,753 | 5,896/6,371 | 5,903/6,371 |
| Patients with a correct V | 196 | 196 | 8 | 8 |

Replacing the patient-specific pause threshold with 950 ms recovered
one of the eight sparse changes. Requiring positive retrieval support
retained all eight sparse changes and only three native changes. Local
evidence alone retained six sparse and four native changes. Raising all
limits by 0.025 retained six in each cohort. All gains came from design
patients. No other development patient benefited.

The [sensitivity analysis](results/apv-stress.json) perturbed derived
features with the remaining inputs fixed. Raising the estimated pause
threshold by 25 ms lost three corrections. Lowering it by 25 ms
added one V and four unscored calls. Increasing the smoothed local
agreement by 0.05 added one V and incorrectly changed one N. Reducing
the retrieval margin by 0.05 lost all three p10432 corrections. A
relative amplitude shift of ±0.05 left decisions unchanged. Using only
the design floors would have changed one N and four unscored calls.
These are simulated perturbations, separate from observed outcomes.

## Independent evaluation

Both patient sets were disjoint from development, the prototype
archives and each other. The selection used annotation counts for
enrichment. No query labels were used at inference. The two samples
have different eligibility rules and comparators.

* [Sparse screen](../../configs/apv.json) used 160 additional Icentia
  s00 patients. Among 64 mixed, 72 ventricular and 24 control recordings,
  12, 14 and one respectively had fewer than ten original detections
  per minute. Nine of the 27 eligible patients had 42 residual S calls.
  No gates opened. The only ventricular beat called S was in p07819.
  Its amplitude ratio was 0.996 and local timing agreement was 0.111.
  Every per-patient confusion matrix was unchanged at both tolerances.
* [Native test](../../configs/apv-native.json) used later recordings of
  24 patients from the [prior screening pool](../../configs/ibv-followup.json).
  They had previously been screened but excluded from both scored
  cohorts. We selected 16 by short-long V burden, four additional
  V-positive recordings by S burden and four V-free S controls.
  Twenty-one patients had 575 S calls. Seven passed the gates.
  Three faint beats and one opposite-polarity beat were corrected,
  one each in p00076 and p08189 and two in p09125. All matched V
  at both tolerances. No unscored call changed.

| Independent metric at ±100 ms | Sparse previous | Sparse adaptive | Native previous | Native adaptive |
| --- | ---: | ---: | ---: | ---: |
| V called S | 1 | 1 | 93 | 89 |
| S precision | 21/36 | 21/36 | 268/476 (56.30%) | 268/472 (56.78%) |
| S recall | 21/79 | 21/79 | 268/584 | 268/584 |
| N recall | 22,866/100,030 | 22,866/100,030 | 90,691/91,287 | 90,691/91,287 |
| V recall | 40/344 | 40/344 | 2,515/2,785 (90.31%) | 2,519/2,785 (90.45%) |
| V precision | 40/44 | 40/44 | 2,515/3,018 | 2,519/3,022 |
| Patients with a correct V | 10 | 10 | 20 | 20 |

Three of seven native patients with V-to-S errors benefited. The number
of patients with at least one correct V did not increase. The native
paired patient bootstrap intervals for S precision and V recall gains
both include zero (10,000 draws, seed 42). The observed improvements
do not establish population-level non-inferiority.

Of the 89 native errors remaining, 62 were in p07991. Median short QRS
correlation was about 0.98 for both V and N templates, with a median
amplitude ratio of 1.19. In p06487, 12 errors remained despite median
V and N correlations of 0.98 and 0.13. Their median amplitude ratio
was 1.03. A follow-up should evaluate intermediate amplitudes and
additional timing context on a new sample. The independent observations
did not change these rules.

## Audit and reproduction

[Full matrices](results/apv-results.json), the [patient table](results/apv-patients.csv)
and the [event ledger](results/apv-events.csv) reconcile both matching
tolerances. The ledger contains each previous V-to-S error and every
automatic change. All independent timelines underwent full one-to-one
rematching. Missed and unresolved references remain in recall denominators.
Q and unmatched calls outside annotation coverage are unscored.

[Raw waveform replay](results/apv-replay.json) compares peak sequences,
previous and updated labels, and changed timestamps for the design and
newly corrected patients. Four historical INCART impulse controls retained
identical matrices. Their 134 F references included 19 unresolved and
115 missed beats, with zero correctly classified. The Icentia sample
provided no reference F. Preservation of F performance remains unverified.

Rebuild [previous caches](isolated_beat_verification.md) first.
The offline review command requires one physical lead and the correct
patient identifier. Use the same timeline as in the paired comparison.
Both modes use future samples. Production and mobile assets are unchanged.

```sh
uv run --locked --group deep python -m scripts.apv_native
uv run --locked --group deep python -m scripts.apv_data
uv run --locked python -m scripts.apv_cache
uv run --locked python -m scripts.apv_train
uv run --locked python -m scripts.apv_report
uv run --locked python -m scripts.apv_stress
uv run --locked --group deep python -m scripts.apv_replay --development
uv run --locked --group deep python -m scripts.apv_replay
uv run --locked python -m pytest -q tests/test_apv.py
uv run --locked --group deep python -m scripts.apv_review lead.csv --lead ECG --fs 250 --patient icentia-p04608 --mode sparse --output sparse.csv
uv run --locked --group deep python -m scripts.apv_review later.csv --lead ECG --fs 250 --patient icentia-p07908 --mode native --output native.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
