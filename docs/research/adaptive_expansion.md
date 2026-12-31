# Adaptive S-to-N correction on a fixed single-lead timeline

The guarded research policy corrected 85 false S calls in three development
records. All 85 aligned to reference N at both ±100 and ±150 ms. The
independent replication had **zero automatic corrections**. The development
gain has yet to transfer to new patients. Production inference, mobile
assets and the peak timeline are unchanged.

## Results against [local rhythm contrast](local_rhythm_contrast.md)

| Development patient | False S before | False S after | Corrected to N | Correct S / reference S | S precision before and after |
| --- | ---: | ---: | ---: | ---: | ---: |
| p02571 | 50 | 47 | 3 | 91 / 117 | 64.54% to 65.94% |
| p08330 | 104 | 80 | 24 | 82 / 169 | 44.09% to 50.62% |
| p09392 | 107 | 49 | 58 | 0 / 0 | 0% to 0% |
| Combined | 261 | 176 | 85 | 173 / 286 | 39.86% to 49.57% |

The target error count fell 32.57%. p09392 was a negative control in the
previous study. Its S recall is undefined. All three patients contributed
to method design and threshold selection, although none entered coefficient
fitting. They count as development cases throughout this study.

Across 324 development patients, S precision rose from 8,203/9,463
(86.68%) to 8,203/9,378 (87.47%). The paired 95% bootstrap interval
for the difference across 10,000 patient resamples was 0.00 to 2.10
percentage points. S recall stayed at 8,203/34,755 (23.60%). Correct N
increased from 157,458 to 157,543 of 1,205,383. V stayed at
4,374/32,878, including 1,450 correct V in p02833. Only S calls can
change, always to N. Missed and unresolved beats count toward recall
denominators. No Icentia segment here had reference F. In the
[four historical INCART controls](results/ace-controls.json) there
were still 19 unresolved and 115 missed F with zero correct F.
These comparisons provide no evidence of effective F detection.

## Independent screens and safety failure

* **First frozen rule** (`53b5d32`). Development had 87 correct switches.
  Among 22 eligible patients from 136 screened, the 11 switches all came
  from p09770. One was N, eight were S, and two were unscored. The patient
  lost eight of 233 correct S out of 446 references. Across the screen
  correct S fell from 1,371 to 1,363 of 4,723 (29.03% to 28.86%).
  False S fell from 169 to 168. All eight harmful changes survived
  omission of any single ensemble member. This rule failed the recall goal.
  See the [initial matrices](results/ace-results.json),
  [event log](results/ace-events.csv) and [audit](results/ace-audit.json).
* **Guard replay** (`887e00d`). Require eight remaining S calls, median
  nearby recurrence count of at least two, and median incoming RR relative
  to the recent mean of at least 0.68. Require a positive margin after
  omitting each model in turn. p09770 had medians of 1 and 0.663.
  Replay retained all 1,371 correct S and left all 169 false S unchanged.
  These 22 patients informed the guard. Replay is exploratory.
* **Fresh replication**. Fourteen of 80 new patients qualified, including
  five with both N and S and nine with no S. Neither candidate rule admitted
  any of 383 remaining S calls. Of those, 42 were unscored. S precision
  stayed at 10/341 (2.93%) and recall at 10/1,901 (0.53%). N remained
  1,075/57,797 and V remained 19/173. There were no changes on which to
  estimate the risk of automatic correction. Of 331 false S, 326 came
  from negative controls. p10915 and p10602 alone had 151 and 160.
  Their median scatter (0.178 and 0.177) exceeded the 0.10 limit.
  Their median recent RR ratios (0.624 and 0.606) also failed the guard.
  Future work on high scatter needs another independent cohort.

Both screens used Icentia11k s00, excluding earlier patient IDs and
duplicate waveform hashes. The [first manifest](../../configs/ace.json)
covered 999 candidates in p09600 through p10599. The
[replication manifest](../../configs/ace-repeat.json) covered 400 in
p10600 through p10999. Require at least 100 reference N. Rank mixed
records by short-long N cycles, then remaining mixed records by S count,
then S-negative controls by cycles, breaking ties by ID. A cycle uses
55–80% and 100–140% of the local 25-interval median. Quotas were
64/24/48 and 40/16/24 respectively. Only records with fewer than ten
original detector peaks per minute entered the recovery evaluation.
This enrichment uses annotations for sampling. Inference uses no labels.
Results apply to these selected segments.

## Model and calibration

1. [Expand candidates](../../src/ace.py) among remaining S on the previous
   timeline. Require valid morphology, template agreement, low scatter
   and no protected beat. Repeated short-long cycles with at least three
   nearby intervals and two repeats can exceed the earlier excursion cap
   of 0.40. Two other routes split variable rhythms by segment density.
   Previous eligibility covered 383 calls in 14 development patients.
   The new gates covered 424 in 20, including 225 newly eligible calls.
   Some previously eligible calls dropped out. p09392 went from 7 to 71.
2. [Fit seven logistic models](../../scripts/ace_train.py) using 7,342
   reference S and 822 reference N among remaining S from 174 other
   development patients. Labels must agree at both matching tolerances.
   Use 18 rhythm and morphology features and ten patient-relative values
   centered at the median, scaled by IQR with a 0.025 floor and clipped
   to ±3. Models share pooled robust scaling. Each omits one fold of
   sorted patients assigned by index modulo seven. Weight classes equally
   and patients equally within class. Penalize between-patient variation
   of class-specific mean logits alongside L2 shrinkage.
3. Combine the tenth percentile of ensemble votes with route-specific
   rhythm evidence. These are ranking scores without a probability
   interpretation. For each route round the highest development score
   on any non-N, unmatched or unscored beat at either tolerance up to
   the next hundredth and add 0.005. The [frozen limits](results/ace-frozen.json)
   are 0.625, 1.755 and 1.875. Calibration overlaps fitting. Omitting
   p05209 from calibration lowers the first limit to 0.585 and costs
   one S there. Omitting p08330 lowers the third to 1.795 and costs
   one S there. Neither calibration nor the [guard](../../src/ace_guard.py)
   guarantees recall preservation.
4. With the guard, restricting corrections to previous eligibility gives
   31 correct changes. Expanded eligibility gives 85, an additional 54.
   Requiring another 0.025 margin leaves 73. All gains are concentrated
   in the three development targets.

## Audit and reproduction

The [guarded matrices](results/ace-guard.json) use keys 36 and 54 for
the matching tolerances in 360 Hz samples. See [patient metrics](results/ace-guard-patients.csv),
[corrections by reference class](results/ace-guard-corrections.csv) and
[changed beats](results/ace-guard-events.csv). Raw single-lead replay
matched the previous and updated timelines on p02571, p08330, p09392
and p09770. The offline audit uses future beats and requires a new
output path. Rebuild the [previous study caches](local_rhythm_contrast.md)
before running the following commands.

```sh
uv run --locked python -m scripts.ace_train
uv run --locked --group deep python -m scripts.ace_data
uv run --locked python -m scripts.ace_report --development
uv run --locked python -m scripts.ace_report
uv run --locked python -m scripts.ace_audit
uv run --locked python -m scripts.ace_guard_report --replay
uv run --locked --group deep python -m scripts.ace_repeat
uv run --locked python -m scripts.ace_guard_report
uv run --locked --group deep python -m scripts.ace_controls
uv run --locked python -m pytest -q tests/test_ace.py tests/test_ace_guard.py
uv run --locked --group deep python -m scripts.ace_review lead.csv --lead ECG --fs 250 --patient icentia-p09392 --output audit.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
