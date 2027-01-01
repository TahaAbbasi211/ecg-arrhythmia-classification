# Cycle length, cross-patient morphology and adaptive margins

**Research only.** The offline verifier corrected 28 of 30 target
V beats that [NCV](non_compensatory_ventricular.md) called S.
The three recordings informed the design of the scoring rules.
They are development cases even though they were excluded from the
prototype bank. The model preserves every peak time and can only
change remaining S calls to V. Production and mobile assets are unchanged.

| Patient | Before | Recovered | Remaining | Selected evidence |
| --- | ---: | ---: | ---: | --- |
| p07416 | 14 | 14 | 0 | Repeated, amplified narrow complexes |
| p07203 | 10 | 8 | 2 | Recurrent short cycles |
| p03786 | 6 | 6 | 0 | Broad, lower-amplitude complexes |

All 28 changes matched the same annotated V at ±100 and ±150 ms.
All eight changes in p07203 had a short following interval by the
[reference audit](results/cld-results.json). The two remaining calls,
at 360 Hz samples 777718 and 782092, lacked that combination of timing
and repeat evidence. For both, the control prototypes were closer than
the ventricular prototypes. They retained their previous labels.

## Method

The [verifier](../../src/cld.py) separates total cycle length from
position within the cycle. It divides the preceding and following RR by
a local typical interval. Their sum gives duration in local cycles.
The preceding interval divided by the sum measures position. The
amplified, broad, inserted and repeated waveform scores combine these
coordinates or absolute durations with local morphology and context.
Only the broad route can use the aligned three-beat view when the
five-beat trace is missing, with additional flank checks. This fallback
was used once among the 35 development changes. Future beats are required.

The [training code](../../scripts/cld_train.py) uses eight shape and
quality measurements without RR inputs for its morphology distance.
It learns up to three median prototypes per patient and class group by
splitting high-variance groups along their widest standardized coordinate.
Only references agreeing at both tolerances contribute. There were
155 ventricular prototypes from 103 donors and 929 N/S prototypes from
499 donors. A patient can contribute to both banks. Retrieval excludes
the query patient and averages the three nearest distinct donors in each
bank. The distance difference contributes bounded evidence, with an
extra penalty for unfamiliar waveforms.

The score subtracts penalties for waveform noise and rhythm variability.
For each route, calibration takes the highest eligible development
control score, rounds up to 0.01 and adds 0.05. Every candidate without a
confirmed V at both tolerances is a control, including unmatched and
unscored events. An initial floor of 0.55 allowed two wrong changes
when individual patients were omitted from threshold estimation.
Raising it to 0.85 gave [frozen limits](results/cld-frozen.json) of
1.10, 0.85, 0.85 and 1.45. Only positive margins authorize a change.
These are empirical scores with no prospective safety guarantee.

## Development and sensitivity

The 715 patients include both previous NCV evaluation samples. Their
14,124 residual S calls contained 1,023 annotated V, including 993
eligible for scoring. All 35 changes in seven patients matched V.
Seven came from four patients outside the targets. Removing all three
targets from threshold estimation and omitting each patient's controls
for their own decisions preserved the 35 recoveries with no wrong
changes. These sensitivity checks hold the bank and design fixed.

| Separately calibrated comparison | Recovered V | Patients helped | Target counts in table order |
| --- | ---: | ---: | --- |
| Shared threshold without noise and variation penalties | 12 | 3 | 10, 0, 1 |
| Without the explicit cycle terms, retaining local interval features | 26 | 5 | 14, 0, 6 |
| Without cross-patient transfer | 35 | 7 | 14, 8, 6 |
| Complete model | 35 | 7 | 14, 8, 6 |

The two 35-change variants shared 34 decisions. Transfer added a V in
p08600 and missed one in p00697. There was no net recovery gain from
transfer in development. At ±100 ms, V recall increased from
40,613/46,872 (86.647%) to 40,648/46,872 (86.721%). V precision increased
from 60.128% to 60.149% and S precision from 24.739% to 24.817%.
N scores and S recall were unchanged.

## Independent patients

Commit `106723b` fixed the model and [first sample](../../configs/cld.json)
before applying the new policy. The frozen NCV comparator grids had
been prepared separately. The screening pool contained 576 later
segments (s01 through s03) from 192 previously unused Icentia11k patients.
Selection used aggregate annotation counts and at most one segment
per patient. Short triples had a V between two N with preceding RR
below 85% and following RR at most 85% of a 31-interval median.

The first sample included 14 short, 12 longer, six mixed and four
V-free S control selections. All 36 passed the existing density screen.
Among 978 S calls, 15 V-to-S errors occurred across five patients.
One failed eligibility and 14 scored below threshold. None of the four
variants changed a prediction. A uniform reduction of the adaptive
limits to admit the highest missed V would first have admitted two
annotated N and one S. The thresholds remained fixed.

After observing the first result, commit `029bb69` reserved a
[second sample](../../configs/cld-second.json) from the remaining patients.
It included all 14 with qualifying short triples and ten ranked by
longer triples. All 24 passed screening. They provided 349 V and
only ten S references, limiting the second sample's evidence for S.

### Pooled and separate results at ±100 ms

| Sample | Patients | V called S | Recovered | V recall before and after | V precision before and after |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 36 | 15 | 0 | 1,699/1,790 | 1,699/5,791 |
| Second | 24 | 0 | 0 | 298/349 | 298/2,830 |
| Combined | 60 | 15 | 0 | 1,997/2,139 | 1,997/8,621 |

There were no changes at either tolerance on independent patients.
The second sample had 276 residual S predictions and no target errors.
It tested for unintended changes only. The first sample's residual
errors were in p09659 (five), p10756 (five), p02881 (three), p10461
and p06251 (one each). **Independent improvement remains unproven.**
At ±100 ms, 127 of 142 missed V were outside the S-to-V correction
scope. Pooled V precision was only 23.16%. An upstream audit of
spurious V predictions and the remaining types of missed V is warranted.
There were no F references. Enriched sampling, repeated beats within a
patient and the high contribution of the three targets limit inference.

## Evidence and reproduction

The [main results](results/cld-results.json) include patient-level
sensitivity and comparisons at ±100 and ±150 ms. Review the
[first event ledger](results/cld-events.csv) and [patient table](results/cld-patients.csv)
alongside the [second results](results/cld-second.json), [second event ledger](results/cld-second-events.csv)
and [second patient table](results/cld-second-patients.csv). Only
eligible margins can trigger a change. The [signal replay](results/cld-replay.json)
reproduced the previous labels, peak locations and changed peaks for
the seven development patients with changes and the five independent
patients with target errors.

Rebuild the [NCV caches](non_compensatory_ventricular.md) first.
The training command reads the development grids directly. The second
evaluation includes preparation of the comparator predictions.

```sh
uv run --locked --group deep python -m scripts.cld_cache
uv run --locked python -m scripts.cld_reserve
uv run --locked python -m scripts.cld_train
uv run --locked --group deep python -m scripts.cld_held
uv run --locked python -m scripts.cld_report
uv run --locked --group deep python -m scripts.cld_replay
uv run --locked python -m scripts.cld_reserve_second
uv run --locked --group deep python -m scripts.cld_second
uv run --locked python -m pytest -q tests/test_cld.py
uv run --locked --group deep python -m scripts.cld_review lead.csv --lead ECG --fs 250 --patient icentia-p07416 --output evidence.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
