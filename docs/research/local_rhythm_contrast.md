# Local rhythm segments and temporal contrast learning

The frozen research policy withheld 5 of 55 false S calls in p02571
and 16 of 120 in p08330 while retaining all 173 correct S. **No
prediction changed on the 18 new patients.** Both named records
were used in development. The deployed classifier, mobile assets
and peak detector remain unchanged.

## Outcomes relative to the [previous rule](adaptive_rhythm.md)

| Sample | Previous false S | Remaining false S | S precision before and after | Correct S / reference S | Recall before and after |
| --- | ---: | ---: | ---: | ---: | ---: |
| p02571 | 55 | 50 | 62.33% → 64.54% | 91/117 | 77.78% |
| p08330 | 120 | 104 | 40.59% → 44.09% | 82/169 | 48.52% |
| All 306 development records | 1,120 | 1,098 | 86.95% → 87.17% | 7,460/33,136 | 22.51% |
| Nine new mixed N/S records | 23 | 23 | 97.00% → 97.00% | 743/1,619 | 45.89% |
| Nine new S-negative controls | 139 | 139 | 0% → 0% | 0/0 | Undefined |
| All 18 new records | 162 | 162 | 82.10% → 82.10% | 743/1,619 | 45.89% |

All 22 scored withdrawals matched N. Each became unresolved X,
so none counts as a recovered N. Five more withdrawals had no
scorable class label, including one in p02571. The two targets
accounted for 21 of 22 fewer scored errors. Only p02733 improved
outside the targets. The development precision gain had a paired
95% bootstrap interval of 0 to 0.60 percentage points over 10,000
whole-patient draws with seed 42. Development gains are exploratory.

### Independent patients

Commit `0a81284` froze the projection, thresholds, scoring code and
[sample](../../configs/lrc.json) before evaluating the new patients.
We screened Icentia11k segment s00 in p08600–p09599, excluding all
previous participants and duplicate waveform hashes. Of 1,000 new
candidates, select 72 with S ranked by short-long N cycles, then 36
others by S count and 36 without S by short-long N cycles. Each
needed at least 100 N beats. The [cycle definition](../../scripts/arm_repeat.py)
uses the reference intervals for sampling only. Ties use patient ID.

Of these 144, the original detector found fewer than ten peaks per
minute for four, five and nine patients respectively. Only those
18 qualify for this rescue pipeline. This enriched sample does
not estimate routine performance. Reference annotations on the
new patients were used only for sampling and outcome evaluation.

Eight of nine patients with confirmed S had a correct S prediction.
Among 1,619 reference S, 558 had no matched peak and 318 were X.
Of the 162 false S, 155 did not meet eligibility criteria. Only
seven reached threshold comparison, all in p09392, which accounted
for 107 errors. None exceeded the cutoff. There was no opportunity
to measure the risk of an actual intervention on these patients.
The observed equality in recall provides no general guarantee.

### Comparisons and sensitivity

| Development variant | False S | Correct S | False S in p02571 | False S in p08330 |
| --- | ---: | ---: | ---: | ---: |
| Previous | 1,120 | 7,460 | 55 | 120 |
| Local rhythm with separately calibrated boundaries | 1,100 | 7,460 | 52 | 104 |
| Contrast and boundaries raised by 0.005 | 1,103 | 7,460 | 52 | 107 |
| Full frozen rule | 1,098 | 7,460 | 50 | 104 |

The projection added two scored withdrawals in aggregate compared
with the local rhythm variant. The latter retains the morphology
requirements. All variants had identical independent scored results.
Of the remaining false S, 34 in p02571 and 80 in p08330 met the
eligibility criteria but stayed below or at the boundary.

The two limits depend on calibration data. Omitting p02571 from
threshold estimation lowered the frequent-interval cutoff to 0.815
and lost two true S there. Omitting p05995 lowered the other cutoff
to 0.830 and lost one true S there. Refit the projection 43 times,
omitting one training patient at a time with the limits fixed.
Twenty of the 22 withdrawals persisted across every refit. However,
11 refits lost one or two correct S in development. Raising both
limits by 0.005 prevented those losses across the 43 refits. These
are sensitivity tests with reused development data. Future evaluation
should test the stricter limits on new patients and report how many
reach each eligibility check before revising the thresholds.

## Method

1. Start with remaining S on the previous rescue timeline. Retain
   dense ventricular patterns and previously protected S. The
   [segmenter](../../src/lrc.py) uses measured intervals with
   bilateral timing context. Break after a gap over 60 seconds,
   at a span over 180 seconds or when two consecutive estimates
   of the local RR period shift by more than 12% in the same
   direction relative to the median of up to five past estimates.
   At least three prior estimates are required for a rate shift.
2. The [projection](../../scripts/lrc_train.py) uses 17 timing
   and morphology features plus six deviations from segment
   medians. For each anchor, choose the nearest same-label and
   opposite-label calls within 90 seconds in the same segment.
   Use only N and S labels agreeing at both matching tolerances.
   Exclude both target patients from weight fitting. This yielded
   1,525 triplets from 43 patients. Weight closer discordant
   pairs more heavily with a 45-second exponential decay and
   normalize total weight per patient. Robustly scale each feature,
   clip to three interquartile ranges, and fit a linear score by
   BFGS. The loss combines squared same-label distance, logistic
   ranking of N above S, and squared weight regularization.
3. Candidate selection requires at least 12 remaining S, recurrent
   RR excursions, four measured calls in the segment, timing
   support and similarity to both patient and cluster pre-QRS
   templates. The pre-QRS windows are proxies without P annotations.
   A local decision boundary accounts for the segment median,
   incoming interval and up to six nearby similar intervals. The
   contrast adjustment is 0.04 times the projection relative to
   its segment median, clipped to a contribution of ±0.04.
4. The [calibration](results/lrc-frozen.json) includes the targets.
   Eleven development patients supplied 156 eligible true S.
   For each recurrence group, round the maximum true-S score
   upward to the next 0.005 grid point, with a minimum of 0.80.
   Withhold only above 0.825 for at least three nearby similar
   intervals or 0.835 otherwise. The scores have no probabilistic interpretation.
   All feature choices and gates were explored on development data.
   Inference uses future observations and no patient labels.

## Verification and reproduction

The [full matrices](results/lrc-results.json), [per-patient counts](results/lrc-patients.csv)
and [withdrawal log](results/lrc-events.csv) use one-to-one matching
at ±100 and ±150 ms with missed and unresolved beats in the recall
denominator. Both tolerances gave the same S results. The [audit](results/lrc-audit.json)
independently rematched both timelines for the five changed
development patients and all 18 independent patients. No N, V or F
prediction changed. The 1,450 correct V in p02833 were preserved.
Icentia provided no F here. The [four INCART controls](results/lrc-controls.json)
retained 19 unresolved and 115 missed F, with zero correct F.
These checks cannot establish effective F recognition.

Rebuild the [prior caches](adaptive_rhythm.md) first. The raw
single-lead CSV replay matched all 4,170 peaks in p02571 and
3,087 in p08330, including both previous and final predictions.
The audit requires a new output path and uses the existing
repeated-channel compatibility input.

```sh
uv run --locked python -m scripts.lrc_labels
uv run --locked python -m scripts.lrc_train
uv run --locked --group deep python -m scripts.lrc_data
uv run --locked python -m scripts.lrc_report --development
uv run --locked python -m scripts.lrc_report
uv run --locked python -m scripts.lrc_audit
uv run --locked --group deep python -m scripts.lrc_controls
uv run --locked python -m pytest -q tests/test_lrc.py
uv run --locked --group deep python -m scripts.lrc_review lead.csv --lead ECG --fs 250 --patient icentia-p02571 --output audit.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
