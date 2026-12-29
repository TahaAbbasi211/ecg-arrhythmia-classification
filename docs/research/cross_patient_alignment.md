# Cross-patient alignment and outlier detection for S beats called V

The research pipeline preserved the [extended reliability fusion
decisions](reliability_fusion.md) and automatically changed two more
beats in SVDB 852. Both match an S annotation. The target now has
**31 S beats called V**, down from 33. The historical held group
improved from 427 to 424 errors. The four single-lead MGH/MF records
improved from 281 to 280. Production assets remain unchanged.

## Reference audit

| Record | 360 Hz detection | Native reference | Offset | S score after fusion | Saving / threshold |
|---|---:|---:|---:|---:|---:|
| SVDB 852 | 352,779 | 125,433 | 3.65 ms | .932 | .805 / .362 |
| SVDB 852 | 541,448 | 192,516 | 9.03 ms | .824 | .401 / .359 |
| MGH/MF 237 | 1,039,581 | 1,039,582 | 2.78 ms | .981 | .932 / .361 |

The [native audit](results/cpa-quality.json) requires one S annotation
within 100 ms of the detection. Peak times and reference symbols are
absent from the decision gate. In 852, S precision rose from 83.70%
to 83.81% and recall from 71.96% to 72.59%. A stricter sensitivity
rule retained only one of the two changes. These records and their
labels were inspected while designing the policy. Treat the results
as retrospective.

## Method

The [frozen model](results/cpa-frozen.json) uses the earlier patient
roles. Of the 114 fit, 52 calibration and 49 risk groups, 107, 49 and
45 contributed residual candidates. All patient IDs stay together.
Repeated hours of long recordings have separate unsupervised window
statistics and one patient ID for inference and aggregation.

* **Alignment.** Average each lead pair's amplitude and sharpness
  descriptors. Preserve the normalized coupling and return intervals.
  Map the remaining selected features towards the fit medians and
  robust scales, clipping the scale ratio to 0.5–2 and the adjustment
  to two fit scale units. The adjustment weight is n/(n+32) for n
  residual candidates. A single candidate receives no adjustment.
  Estimate raw and aligned class centres independently using the fit
  set. Each class distance uses the three closest distinct donors,
  excluding the query patient's prototypes.
* **Outlier check.** Measure the nearest aligned and raw class
  distances and the largest absolute change in class distance.
  Divide by the calibration 95th, 95th and 97.5th percentiles,
  respectively. A maximum above one vetoes additional changes.
  These empirical cutoffs give no distribution-free risk guarantee.
  The check applies to surviving candidates only.
* **Adaptive evidence.** The shifted prior gets less weight as its
  S score diverges from the original model. The conditional S/V log
  odds incorporate a capped donor contrast and RR pseudo-votes
  discounted by temporal support and sample size. Keep the combined
  S and V probability mass fixed. The repeat route uses at least
  30 S votes, a ratio above three to one and an earlier provisional
  anchor. It allows plausible S distances even when V is closer.
  Ordinary changes require agreement with the aligned donors.
  A higher required cost saving compensates for weaker temporal
  evidence and greater outlier scores.
* **Single-lead input.** Duplicate the one physical channel only to
  satisfy the two-input feature pipeline. The repeated signal offers
  no independent lead confirmation. Offline context uses the complete
  recording window.

## Historical and external evaluation

The [paired archive](results/cpa-records.json) and [summary](results/cpa-summary.json)
store results at 100 and 150 ms. In 222 held groups, af-03 gained one
S and s3077 gained two. Removing alignment from the donor comparison
recovered six held S but incorrectly changed one N and lost two V
on the first 52 Icentia patients. Removing only the outlier veto added
an unmatched historical detection. Disabling fusion left both new
852 corrections unresolved.

### New single-lead patients

Commit `96b5484` reserved segment s00 for two groups of 26 distinct
Icentia11k patients, screening IDs 0–119 and 120–239 independently.
Within each block, take the 20 highest published S counts and then
six remaining records with the most V. Selection enriches the sample
for errors of interest and does not estimate population prevalence.
The [manifest](../../configs/cpa.json) pins the raw signal, header and
annotations. The model was frozen in `1fdf0ec8`. The prototype banks,
alignment parameters and outlier cutoffs were fitted without Icentia
labels. The first 52 records informed the subsequent rule design.

There were 238 S beats called V on the first 52 patients. Of 233 on
the residual grid, 17 exceeded the outlier bounds. The primary rule
made no changes. After inspecting this sample we tested an additional
route for shorter RR pairs, at least five S votes, and an S/V vote
ratio between one and three. It requires an aligned S distance below
the N distance, within 20% of the V distance, and a sufficient
expected cost saving. Replay recovered three S on two patients.
These three changes cannot be counted as independent confirmation.

Commit `8b2f513` preserved the initial results and fixed the additional
rule before evaluating the [next cohort](../../configs/cpa-repeat.json).
This cohort uses IDs 240–479, taking 32 S-enriched and eight V-enriched
records with distinct patient IDs and waveform hashes. The
[follow-up](results/cpa-followup.json) separates both rules and reports
detector coverage.

| Single-lead Icentia group | Patients with S called V | Previous errors | Frozen policy | With additional route |
|---|---:|---:|---:|---:|
| Initial sample, 52 patients | 24 | 238 | 238 | 235 |
| Independent confirmation, 40 patients | 19 | 867 | 864 | 864 |

Both policies corrected three S beats on two of the 40 confirmation
patients. Two came from p00286 and one from p00385. The additional
route gained no further corrections in that group. The primary
policy remains the research default. Of 867 errors, 788 were on the
residual grid. The three corrections recovered 0.35% of all 867
errors. At 100 ms S recall increased from 42.54% to 42.58%, S
precision increased from 80.09% to 80.10%, and V recall stayed at
93.52%. At both 100 and 150 ms, there were no observed incorrect
changes or per-patient regressions with either policy. N metrics were
unchanged. F metrics were unchanged in cohorts that include F labels.
These small numbers do not establish clinical non-inferiority.

### Detection coverage limits

The [signal audit](results/cpa-quality.json) flagged 11 of the 92
Icentia segments with fewer than ten detected peaks per minute.
This is a research diagnostic for possible detector failure. All
segments remain in the reported metrics. The classifier cannot
recover beats missing from its input grid.

Across those 11 segments, only 12 of 1,531 S annotations matched
an original centre within 100 ms. A separate detector experiment
clipped amplitudes around the median using four times the difference
between the 98th and 2nd percentiles on either side. S matches rose
to 651, while unmatched centres increased from 164 to 1,693. These
are peak matches only. Clipping is excluded from all classification
results. The next evaluation should measure missed beats and false
peaks together on unseen single-lead recordings before changing
the detector.

## Reproduction

Use the previous study's local feature caches. Source waveforms,
intermediate matrices and audit CSV files stay outside Git.

```sh
uv run --locked python -m scripts.cpa_data
uv run --locked python -m scripts.cpa_cache
uv run --locked python -m scripts.cpa_train
uv run --locked --group deep python -m scripts.cpa_external
uv run --locked python -m scripts.cpa_report
uv run --locked --group deep python -m scripts.cpa_repeat
uv run --locked python -m scripts.cpa_followup
uv run --locked python -m scripts.cpa_quality
uv run --locked python -m pytest -q tests/test_cpa.py
uv run --locked --group deep python -m scripts.cpa_review signal.csv --leads A B --fs 128 --patient svdb-852 --output audit.csv
uv run --locked --group deep python -m scripts.cpa_review one.csv --single-lead A --fs 360 --patient mghdb-mgh237 --followup --output sensitivity.csv
```

Data credit goes to Tan et al. (2022), [Icentia11k Single Lead Continuous
Raw Electrocardiogram Dataset v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
The source is available under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The single-lead results use derived counts and repeated-channel
research experiments. The source supplies N, S, V and Q beat labels
and no F examples. See also [SVDB](https://physionet.org/content/svdb/1.0.0/)
and [MGH/MF](https://physionet.org/content/mghdb/1.0.0/).
