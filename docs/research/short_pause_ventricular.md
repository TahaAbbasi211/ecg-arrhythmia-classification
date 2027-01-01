# Short-pause ventricular verification and local beat alignment

**Research only.** The new verifier recovered **31 of 39** V beats
previously called S in three development recordings. All three
informed feature and threshold design. They came from the first
independent sample in the [HBM study](hierarchical_morphology.md).
They are development cases in this experiment.

| Patient | V called S after HBM | Corrected | Remaining |
| --- | ---: | ---: | ---: |
| p00980 | 22 | 19 | 3 |
| p02249 | 9 | 4 | 5 |
| p09782 | 8 | 8 | 0 |
| Total | 39 | 31 | 8 |

In p00980 the wide route recovered 14 and recurrent morphology
recovered five. All four changes in p02249 came from the attenuated
route. The eight changes in p09782 formed a single contiguous episode.
They do not represent eight independent observations. Two more V were
recovered in p00267 and five in p05384. All 38 matched the V reference
at both ±100 and ±150 ms.

## What changes

The [offline verifier](../../src/spv.py) can change a remaining S to V.
It preserves the ordered 360 Hz peak timeline and never moves reference
labels. The [alignment step](../../src/spv_features.py) moves only the
analysis window. On a 250 Hz sampling grid it maximizes local slope
energy over a 64 ms window, searching up to 64 ms on either side of
the original detection with a preference for smaller offsets.
It compares the centered QRS and derivative with a local median
normal template and searches for similar earlier or later premature
beats. It requires no annotation input. Future beats are used.

The adaptive RR estimate uses the median interval of up to 64 nearby
normal anchors identified from HBM predictions. The model scores five
patterns with continuous margins.

* **Episode** uses at least four consecutive S predictions, the
  within-run rhythm, width, amplitude variation and flanking beats.
* **Wide** combines relative and absolute QRS width with local rhythm
  and waveform agreement.
* **Attenuated** checks reduced amplitude, slope and the signal
  surrounding the QRS.
* **Recurrent** uses similar premature beats and predicted V support.
* **Paired** checks whether two short intervals together resemble one
  typical cycle. It also requires evidence of recurring morphology.

The short-interval endpoint uses a following RR at most 85% of the
local reference RR on beats with valid features. A second endpoint
counts the sum of coupling and following intervals below 1.90 times
the reference RR. These are operational timing measures. There are no
separate clinical annotations for compensatory pauses. Of the 38
development recoveries, 23 met the 85% condition, 35 had a following
RR below the local median and all 38 met the short-cycle definition.

## Calibration and comparison

[Commit e2de35d](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/e2de35d)
froze the [verifier and calibration](results/spv-frozen.json) and
[first reservation](../../configs/spv.json) before scoring the
independent patients. The [calibrator](../../scripts/spv_train.py)
treats candidates lacking confirmed V at either tolerance as controls.
This includes Q and unmatched calls. For each route and feature view,
it takes the largest eligible control score per patient, requires at
least 30 control patients and rounds the highest maximum up to 0.01,
adding 0.06. It also imposes development-selected minimum limits of
1.00, 1.20, 1.90, 1.50 and 1.10 in the route order above.

The main policy accepts positive aligned margins. An original-window
match can supplement them only if it passes its own threshold, both
views are eligible and the **same route** in the aligned view has a
margin above −0.75. No new prediction votes on another beat. The
global comparison keeps alignment and replaces the local RR median
with the recording-wide anchor median.

| Method | Development V recovered | First independent V recovered |
| --- | ---: | ---: |
| Global RR, aligned | 13 | 0 |
| Local RR, original window | 32 | 1 |
| Local RR, aligned window | 34 | 0 |
| Local RR, both windows | 38 | 1 |

All thresholds were fitted on development only. When each patient's
controls were removed from calibration in turn, the main policy
retained the same decisions. The original-window comparison changed
one N already called S to V and the global comparison changed one
unscored Q. Removing all three targets from calibration together
preserved the 38 primary recoveries. These checks keep the design
and threshold floors fixed. Of 1,014 development errors in 93 patients,
only 38 in five patients were corrected. The three targets account for
31 of them.

## First independent sample

Selection ranked patients by aggregate V burden outside the earlier
short-long screening pattern, with 16 mixed cases, 18 additional
ventricular cases and six V-free S controls. Two records had fewer
than ten detected peaks per minute. The 38 remaining patients had
357 residual S calls. Of these, 248 were eligible, including all
11 V-to-S errors across three patients.

The only change was a true V at peak 138459 in p10672. Its following
interval was 72.1% of local RR. The aligned window shifted by −16 ms.
It supported an original-window match on the wide route. Eight errors
remained in p09497 and two in p01606. At ±100 ms, V recall increased
from 296/368 to 297/368 and S precision from 45.690% to 45.887%.
Whole-pipeline V precision remained low at 22.164%. Patient-paired
bootstrap intervals for both gains included zero.

## Short-interval replication

After inspecting the first results, [commit 395c2c8](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/395c2c8)
reserved [24 more patients](../../configs/spv-confirmation.json).
The [screen](../../scripts/spv_reserve.py) ranked unused s00 records
with at least 100 N and two V by counts of annotated V with coupling
below 75% and a following interval at most 85% of the 31-interval
reference median. It selected eight mixed cases and 16 additional
ventricular cases. These annotation counts were used for selection
only. They do not estimate population prevalence and differ from the
inference-time features derived from predicted beats.

The frozen policy made no changes in this sample. Of 391 S predictions,
278 were eligible, including all 14 V-to-S errors across five patients.
The largest remaining counts were five in p03151 and four in p02993.
No threshold was readjusted after independent evaluation.

| At ±100 ms | Development | First independent | Replication | Independent combined |
| --- | ---: | ---: | ---: | ---: |
| Patients | 588 | 38 | 24 | 62 |
| V called S before → after | 1,014 → 976 | 11 → 10 | 14 → 14 | 25 → 24 |
| Short-interval errors recovered / total on predicted grid | 23/181 | 1/11 | 0/9 | 1/20 |
| S precision | 34.491% → 34.674% | 45.690% → 45.887% | 4.464% unchanged | 21.303% → 21.340% |
| V recall | 86.687% → 86.771% | 80.435% → 80.707% | 67.066% unchanged | 76.262% → 76.449% |
| V precision | 62.093% → 62.115% | 22.106% → 22.164% | 30.939% unchanged | 23.986% → 24.031% |

All 25 independent errors were scored. Only one was corrected, also
recovered by the original-window comparison. The first result did
not replicate. The combined 95% patient bootstrap intervals included
zero for both V recall gain (0 to 0.611 percentage points) and S
precision gain (0 to 0.315 percentage points). There was no observed
loss of N, S or V precision or recall for individual patients at either
tolerance. No F reference beats were available. Production and mobile
assets remain unchanged.

## Independent check of timing

The [post-hoc audit](results/spv-timing.json) matched each change
to the same annotated V at both tolerances. It checked the reference
intervals separately from the detected grid. It required non-Q
neighbors, both intervals between 0.2 and 2 seconds and at least eight
nearby annotated N-N intervals to estimate typical RR.

* In p10672 the reference following interval was 69.0% of typical RR.
  The two intervals together measured 1.062 times typical RR.
* In development, 19 of 38 changes had adequate timing references.
  Twelve met the 85% threshold and all 19 met the short-cycle rule.
* All 19 changes in p00980 matched annotated V beats, but gaps in the
  neighboring annotations prevented separate verification of timing.
  Their predicted intervals cannot establish a reference pause type.

## Audit and reproduction

[Full results](results/spv-results.json), the
[beat ledger](results/spv-events.csv) and [patient table](results/spv-patients.csv)
cover the first comparison. The [replication](results/spv-confirmation.json)
includes combined estimates and has its own [ledger](results/spv-confirmation-events.csv)
and [patient table](results/spv-confirmation-patients.csv).
The [audit script](../../scripts/spv_report.py) verifies the previous
patient table and rematches changed predictions at both tolerances.
Class order is N, S, V, F, Q and unmatched. Q and unmatched calls
outside annotation coverage are unscored. Missed references remain
in recall denominators. Ineligible scores cannot trigger a decision.
The [first replay](results/spv-replay.json) and replication replay
reconstruct the entire chain from a single physical lead without
annotation inputs for changed patients and independent patients
with residual errors.

Rebuild the [HBM caches](hierarchical_morphology.md) first.
Use the same locked environment throughout.

```sh
uv run --locked --group deep python -m scripts.spv_data
uv run --locked python -m scripts.spv_cache
uv run --locked python -m scripts.spv_train
uv run --locked python -m scripts.spv_report
uv run --locked --group deep python -m scripts.spv_replay
uv run --locked --group deep python -m scripts.spv_reserve
uv run --locked --group deep python -m scripts.spv_confirmation
uv run --locked python -m scripts.spv_timing
uv run --locked python -m pytest -q tests/test_spv.py
uv run --locked --group deep python -m scripts.spv_review lead.csv --lead ECG --fs 250 --patient icentia-p00980 --output evidence.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
