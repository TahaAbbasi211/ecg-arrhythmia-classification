# Beat context and intermediate-amplitude morphology

The [previous stage](patient_adaptive_pauses.md) left 87 ventricular
beats labeled S in the three requested recordings. The new offline
policy correctly relabeled **61 of 87 (70.1%)**. Each change matched
a reference V at both ±100 and ±150 ms. All three patients informed
design. These results measure fit to known errors.

| Patient | Timeline | V called S before | Corrected | Remaining |
| --- | --- | ---: | ---: | ---: |
| p07991 | Native | 62 | 43 | 19 |
| p06487 | Native | 12 | 10 | 2 |
| p04608 | Sparse | 13 | 8 | 5 |

## Decision procedure

1. Preserve every peak time and examine only remaining S labels.
   Align each query to an upstream proposal within seven samples at
   360 Hz. Skip secondary deflections within 130 samples when finding
   neighboring cycles. Use a 31-beat median to normalize intervals.
2. Fit [patient-specific ridge discriminants](../../src/bcm_features.py)
   on high-quality upstream N and V proposals, excluding all aligned
   S queries. These are pseudo-labels. Use 40–800 N and 6–300 V
   examples, equal total weight per class and fixed ridge penalty 0.6.
   The joint model uses four surrounding intervals, neighboring
   amplitudes and normal correlations, QRS shape and slope, relative
   amplitude, a slope-based width proxy, and the 64–380 ms recovery
   waveform. Separate fits provide rhythm, morphology and recovery
   diagnostics. Decisions require at least ten V examples.
3. [Three routes](../../src/bcm.py) require two good flanking N
   proposals, adequate signal quality and zero close N matches in
   shape and timing. For intermediate amplitudes (0.55–1.85 times
   median N), require at least one close V match. When QRS shapes
   are ambiguous, require an initial S proposal, premature coupling,
   a pause, stable neighboring cycles and compatible recovery. Combine
   the strongest of early timing, stable positive retrieval and
   elevated amplitude with the joint score. The initial S condition
   excluded a development N in p04967. For distinct shapes, require
   a narrow width proxy and positive retrieval, then combine the joint
   score, shape gap and retrieval. A third route handles large original
   V proposals with strong recovery and flanking normal correlations.
   Keep S when no route clears its limit.
4. Set each [score limit](results/bcm-frozen.json) to the greater of
   a design floor and the maximum development negative score rounded
   up to 0.001 plus 0.020. Treat any call lacking V confirmation at
   either tolerance as negative, including unscored calls. Scores
   are discriminants, without probability or risk guarantees.

| Route | Eligible | Patients | Negatives | Limit |
| --- | ---: | ---: | ---: | ---: |
| Ambiguous | 64 | 3 | 13 | 0.013 |
| Distinct | 10 | 1 | 0 | 0.450 |
| Large | 13 | 1 | 4 | 0.957 |

The distinct route depends entirely on its design floor. Patient
identifiers and reference labels are absent from the scoring rule.
[Commit fdd73e6](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/fdd73e6)
froze the policy, limits and selection code before independent scoring.

## Paired development comparison

The 573 sparse and 36 native recordings include the preceding
evaluation cohorts. Patient p05315 occurs in both with zero residual S
calls. The sparse timeline reconstructs missed beats. The native
timeline retains the existing detections. Report them separately.

| Metric at ±100 ms | Sparse previous | Sparse adaptive | Native previous | Native adaptive |
| --- | ---: | ---: | ---: | ---: |
| V called S | 65 | 57 | 94 | 41 |
| S precision | 88.37% | 88.44% | 60.07% | 65.88% |
| S recall | 10,148/43,879 | 10,148/43,879 | 361/771 | 361/771 |
| N recall | 273,304/2,150,805 | 273,304/2,150,805 | 132,100/134,098 | 132,100/134,098 |
| V recall | 7,040/55,097 | 7,048/55,097 | 8,422/9,156 | 8,475/9,156 |
| Patients with a correct V | 206 | 206 | 28 | 28 |

Only 20 of 13,074 sparse and 67 of 751 native S calls passed the
gates. All gains came from the three design patients. With gates held
fixed, substituting the morphology score for the joint score recovered
seven sparse V and 48 native V but changed one reference N to V.
Substituting the rhythm score recovered zero sparse and 53 native V.
Zeroing the retrieval margin recovered eight sparse and 39 native V.
Raising all three limits by 0.025 retained six sparse and 49 native V.

Of 19 residual errors in p07991, eight reached the ambiguous score
but fell below the limit. The other 11 failed eligibility. Both
remaining errors in p06487 lacked local V support and had stronger
shape similarity to N. In p04608 only one of the five remaining
errors reached scoring. Each had a width proxy at least 1.37 times
the patient baseline.

The [sensitivity analysis](results/bcm-stress.json) varied one derived
feature at a time. Raising relative amplitude by 0.05 incorrectly
changed four true S to V. Reducing the coupling ratio by 0.01 added
two V and lost two S. Increasing retrieval margin by 0.025 added
one V and lost one S. Refitting only the limits with each eligible
patient excluded retained all 61 corrections and added one V.
This diagnostic shares the route design and cannot measure transfer
to unseen patients. No limits were adjusted after independent scoring.

## Independent evaluation

Both patient sets were disjoint from each other, development and the
retrieval archives. Reference counts enriched the samples for arrhythmia.
These cohorts cannot estimate population prevalence.

* The [sparse screen](../../configs/bcm.json) included 160 additional
  Icentia s00 recordings. Seven of 64 mixed, 11 of 72 ventricular and
  two of 24 controls met the threshold of fewer than ten original
  detections per minute.
* The [native comparison](../../configs/bcm-native.json) used 36
  additional patients from the [prior screening pool](../../configs/ibv-followup.json)
  who had been excluded from earlier scored cohorts. The later
  segments included 24 selected by short-long V burden, eight
  additional V-positive cases ranked by S count and four V-free S
  controls.

| Independent metric at ±100 ms | Sparse previous | Sparse adaptive | Native previous | Native adaptive |
| --- | ---: | ---: | ---: | ---: |
| V called S | 1 | 1 | 95 | 94 |
| S precision | 41/105 | 41/105 | 368/1,013 (36.33%) | 368/1,012 (36.36%) |
| S recall | 41/82 | 41/82 | 368/494 | 368/494 |
| N recall | 21,789/78,470 | 21,789/78,470 | 157,127/159,883 | 157,127/159,883 |
| V recall | 33/287 | 33/287 | 1,484/1,738 (85.39%) | 1,485/1,738 (85.44%) |
| V precision | 33/37 | 33/37 | 1,484/5,000 | 1,485/5,001 |
| Patients with a correct V | 10 | 10 | 31 | 31 |

Ten sparse patients had 111 S calls. None passed the gates.
The sole V called S in p09209 lacked valid context. Across 31 native
patients with 1,313 S calls, only one passed. The ambiguous route
corrected p07897 at sample 12,083 on the 360 Hz grid. Both matching
tolerances confirmed V. All comparison variants made this same change.
Every other independent prediction was unchanged. The paired patient
bootstrap interval for native S precision gain includes zero. Evidence
for broader transfer is weak.

Of the remaining 94 native errors, 57 were in p09355. None of those
57 had close V support. In contrast, 16 of 17 in p00802 had competing
N support. A follow-up should test how to distinguish these two cases
with additional patients and perturbation checks before relaxing
any gate. The present evaluation patients would then be development
cases.

## Audit and reproduction

[Full matrices](results/bcm-results.json), the [patient table](results/bcm-patients.csv)
and the [event ledger](results/bcm-events.csv) reconcile both matching
tolerances. The ledger contains each previous V-to-S error and every
automatic change. All independent timelines underwent full one-to-one
rematching. Missed and unresolved references remain in recall denominators.
Q and unmatched calls outside annotation coverage are unscored.

[Raw waveform replay](results/bcm-replay.json) compares peak sequences,
previous and updated labels, and changed timestamps for the design and
newly corrected patients. Four historical INCART impulse controls retained
identical matrices. Their 134 F references included 19 unresolved and
115 missed beats, with zero correctly classified. The Icentia sample
provided no reference F. Preservation of F performance remains unverified.

Rebuild [previous caches](patient_adaptive_pauses.md) first.
The offline review command requires one physical lead and the correct
patient identifier. Use the same timeline as in the paired comparison.
Both modes use future samples. Production and mobile assets are unchanged.

```sh
uv run --locked --group deep python -m scripts.bcm_native
uv run --locked --group deep python -m scripts.bcm_data
uv run --locked python -m scripts.bcm_cache
uv run --locked python -m scripts.bcm_train
uv run --locked python -m scripts.bcm_report
uv run --locked python -m scripts.bcm_stress
uv run --locked --group deep python -m scripts.bcm_replay --development
uv run --locked --group deep python -m scripts.bcm_replay
uv run --locked python -m pytest -q tests/test_bcm.py
uv run --locked --group deep python -m scripts.bcm_review lead.csv --lead ECG --fs 250 --patient icentia-p04608 --mode sparse --output sparse.csv
uv run --locked --group deep python -m scripts.bcm_review later.csv --lead ECG --fs 250 --patient icentia-p07991 --mode native --output native.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
