# Non-compensatory ventricular timing and multi-beat morphology tracking

**Research only.** The offline verifier corrected all 17 V beats called S
in the three target recordings after [SPV](short_pause_ventricular.md).
All three patients informed design and belong to development. **No independent gain was observed across 65 new patients.** The new
policy preserves the 360 Hz peak timeline and can only change S to V.
The deployed model and mobile assets are unchanged.

| Development patient | V called S | Corrected | Remaining | Evidence used |
| --- | ---: | ---: | ---: | --- |
| p09497 | 8 | 8 | 0 | Attenuated QRS |
| p03151 | 5 | 5 | 0 | Two paired, three recurrent |
| p02993 | 4 | 4 | 0 | Preserved amplitude |

The [reference timing audit](results/ncv-results.json) matched all 17 to
the same annotated V at both ±100 and ±150 ms. In 14, the next RR was
at most 85% of the local annotated N–N median and the combined cycle was
below 1.90 times that median. Three p03151 recoveries had longer following
intervals and used the recurrent route. The two timing criteria are
proxies. The database supplies no explicit clinical pause label.

## How decisions are made

The [feature extractor](../../src/ncv_features.py) selects consecutive
predicted N beats with stable local RR. It requires 24 anchors overall
and at least 12 nearby, uses up to 72 and excludes the five-beat query.
It uses median RR and a robust scale of 1.4826 times the median absolute
deviation with a floor of 2.5% of median RR. The model compares the
coupling interval, following RR, their sum and the flanking deviations
against this local rhythm.

For each of five consecutive beats it compares QRS shape and slope to a
local median template over shifts of up to 24 ms. It retrieves other
early beats more than two seconds away at similar absolute or relative
coupling. Evidence includes agreement of the adjacent waveforms, cycle
length and similarity to prior V calls. Future beats are required.
The verifier uses no patient ID or reference label as a feature.

The [decision rule](../../src/ncv.py) combines timing, morphology and
noise evidence into four scores. Three routes model short cycles with
attenuated amplitude, preserved amplitude or repeated pairs. The fourth
scores longer cycles with recurrent ventricular morphology. Invalid
windows, insufficient evidence and nonpositive margins retain the SPV call.

[Calibration](../../scripts/ncv_train.py) treats any eligible development
candidate lacking V confirmation at both tolerances as a control, including
Q and unmatched events. Each route uses the highest per-patient control
maximum, rounded up to 0.01 plus 0.05, subject to development floors of
1.15, 1.15, 1.35 and 1.40. The resulting [limits](results/ncv-frozen.json)
are 1.15, 1.17, 1.35 and 1.40. They are empirical thresholds with no
prospective risk guarantee. Commit `3e71183` fixed these rules before
independent scoring.

## Development comparison

The 650 previous SPV patients had 10,340 remaining S calls. Of 1,000
V-to-S errors, 969 passed eligibility. All 23 changes matched V at
both tolerances, including 15 with short following intervals by reference.
Six recoveries came from four other patients, three in p03768 and one
each in p00267, p04964 and p07799. The targets contributed 17 of 23
recoveries, so dependence on a small number of patients remains high.

| Separately calibrated variant | V recovered | Patients helped | Target counts in table order |
| --- | ---: | ---: | --- |
| Fixed spread at 6% of local median RR | 16 | 5 | 8, 5, 0 |
| Single-beat morphology without neighbor or repeat evidence | 18 | 5 | 8, 4, 4 |
| Adaptive spread and multi-beat tracking | 23 | 7 | 8, 5, 4 |

At ±100 ms V recall rose from 39,684/45,798 (86.650%) to 39,707/45,798
(86.700%). V precision increased from 61.117% to 61.131% and S precision
from 33.699% to 33.799%. N metrics and S recall were unchanged.
Removing the three targets from calibration left all 23 decisions intact.
Leaving each patient's controls out for that patient's decisions recovered
24 V with no other changes. These checks cover threshold sensitivity
only. They cannot remove the influence of feature design.

## Independent evaluation

The [first reservation](../../configs/ncv.json) excluded earlier patients,
prototype donors and duplicate signals. It ranked Icentia11k s00 segments
by aggregate reference counts of early V with a short combined cycle,
alongside V-free S controls. Seven of 48 signals failed the previous
screen of at least ten detected peaks per minute. The 41 analyzed patients
included 12 mixed, 22 ventricular and seven control selections.

The first sample had 1,384 S calls. All seven V-to-S errors across five
patients were eligible. Three had a short estimated following interval.
No variant changed a prediction. At ±100 ms V recall stayed at 184/256
(71.875%) and V precision at 184/1,298 (14.176%). Three errors were in
p10443 and one each in p08164, p08758, p07365 and p01624.

A post-hoc check of [eligible margins](results/ncv-events.csv) found the
highest missed V in p08758 at −0.741. A uniform reduction of all limits
large enough to accept it would first admit six N, two S and one unmatched
peak at both tolerances. The N events were already called S. Moving them
to V would add false V calls. The two S events would lose correct calls.
The limits remained fixed.

### Second sample

After the first evaluation, commit `0926d4c` reserved a
[second sample](../../configs/ncv-confirmation.json). Among unused patients
with at least 100 N and one V in s00, the 128 highest V counts determined
the screening pool. Across 384 segments from s01 through s03, ranking
favored annotated N–V–N triples with both intervals short relative to a
31-interval median. One segment per patient was allowed. All 24 selected
signals passed the density check. This evaluation used physical signals
directly and loaded beat labels for scoring after inference.

Of 2,423 S calls, 39 were reference V across eight patients. Four failed
eligibility and 35 scored below threshold. The five highest eligible
margins belonged to p07203, with the closest at −0.38. The largest
residual counts were 14 in p07416, 10 in p07203 and six in p03786.
Reference timing showed 17 short following intervals and 26 short
combined cycles. The detector estimated 15 short following intervals
on valid windows. The timing definitions and input peaks differ.

### Independent outcomes at ±100 ms

| Sample | Patients | V called S | Eligible errors | Recovered | V recall before and after | V precision before and after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 41 | 7 | 7 | 0 | 184/256 | 184/1,298 |
| Second | 24 | 39 | 35 | 0 | 722/818 | 722/1,292 |
| Pooled | 65 | 46 | 42 | 0 | 906/1,074 | 906/2,590 |

Neither sample had a changed prediction at either tolerance. N, S and V
metrics remained unchanged. There were no F references in any sample.
The two samples were enriched using aggregate annotation counts and
cannot estimate population prevalence. The unchanged predictions give
no evidence for an improvement on new patients or for the safety of
more permissive thresholds. The low baseline precision, including
23 correct S calls out of 2,296 scored S predictions on the second
sample, remains a limitation. Keep this policy offline. A further
study should separate short cycles from near-normal following intervals
and test any revised scores on newly reserved patients.

## Evidence and reproduction

The [results](results/ncv-results.json) report both tolerances with
missed reference beats in the recall denominator. The [patient table](results/ncv-patients.csv)
tracks S and V true and false positives and unscored changes. The
[physical-lead replay](results/ncv-replay.json) reproduced the candidate
grid, features and decisions for all seven development patients with
changes and all five patients with residual errors in the first
independent sample. The [second report](results/ncv-confirmation.json)
contains per-patient confusion matrices, event evidence and a separate
[patient table](results/ncv-confirmation-patients.csv).

Rebuild the [SPV caches including confirmation](short_pause_ventricular.md)
first. Use a fresh output filename for the optional single-lead audit.

```sh
uv run --locked --group deep python -m scripts.ncv_data
uv run --locked python -m scripts.ncv_cache
uv run --locked python -m scripts.ncv_train
uv run --locked python -m scripts.ncv_report
uv run --locked --group deep python -m scripts.ncv_replay
uv run --locked python -m scripts.ncv_reserve
uv run --locked --group deep python -m scripts.ncv_confirmation
uv run --locked python -m pytest -q tests/test_ncv.py
uv run --locked --group deep python -m scripts.ncv_review lead.csv --lead ECG --fs 250 --patient icentia-p09497 --output evidence.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
