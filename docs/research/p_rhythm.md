# Patient-relative pre-QRS and rhythm evidence for residual V calls

**Decision.** Keep the new rule optional for offline research. In 112
additional hours of Long-Term AF the rule correctly changed another
95 N and four S beats from V. The number of patients with at least
one correct reclassification rose from seven to 15 of 56. Most of the
gain was in N, with 68 of 99 corrections on record 112.

## Results

| Evaluation | False V before → after | N recovered | S recovered | Patients helped before → after |
|---|---:|---:|---:|---:|
| Held-out identifiers, historical | 9,994 → 9,879 | 114 | 1 | 9 → 12 of 112 |
| Long-Term AF, 180–240 min | 3,528 → 3,474 | 54 | 0 | 4 → 10 of 56 |
| Long-Term AF, 240–300 min | 3,101 → 3,056 | 41 | 4 | 6 → 10 of 56 |
| Both new hours, grouped by identifier | 6,629 → 6,530 | 95 | 4 | 7 → 15 of 56 |
| Both hours, held-out AF subset | 4,190 → 4,112 | 74 | 4 | 3 → 4 of 14 |

These rows overlap. The new hours mainly measure temporal stability.
The 14-person subset also excludes all identifiers used to develop
the new layer. In that subset, all 734 correct V decisions remained
among 1,266 references. The 78 additional corrections include 68 from
a single recording. The additional S recoveries came from records
110 and 114. This is limited evidence for broader S recovery.

Across both new hours, 14 patients benefited from the new layer,
including eight previously unserved patients. V precision rose from
43.99% to 44.36%, V F1 from 55.09% to 55.38%, and recall remained
73.69% (5,206 of 7,065). The relative decrease in false V was 1.49%
with a paired 95% bootstrap interval of 0.46–2.25%. Excluding record
112 left 31 corrections. One N beat on record 115 had already been
changed from V to S by the preceding classifier during minutes
180–240. This layer only revisits remaining V calls and left that
error in place.

The historical held-out comparison preserved all 3,908 correct V
calls among 4,953 V references. V precision rose from 28.11% to
28.35% and V recall remained 78.90%. False V fell by 1.15% (paired
95% interval 0.09–1.86%). The AF subset supplied 111 corrections,
including 104 from record 112. European ST-T contributed four N
corrections. All 331 false V in the 19 held-out SVDB recordings
remained, including 223 S beats. No patient in this SVDB subset
received a new correction.

Of the 223 SVDB S errors, 127 had recurrence features and 126 had
enough S anchors. Within those 126, 115 met the early coupling rule,
59 passed the QRS error limit, 52 passed the pre-QRS checks, 45
passed the patient rank limit and only 14 passed separation from
both N and V. These individual checks overlap. None passed all
conditions. Improving separation of the competing classes is the
next priority for this subgroup.

There were zero incorrect additional changes across 625 record
windows at both tolerances. The per-window checks found no V recall
loss or N, S or F precision, recall or F1 decline. The audit includes
development and repeated recordings. The held-out group had 52
confirmed F beats and zero correct F calls both before and after.
Neither new AF window had a reference F.

In the historical held-out group, removing the final pre-QRS checks
introduced two incorrect changes. Removing the temporal checks
introduced one. Removing the patient-relative rank introduced four.
Each variant lost correct V calls in at least one patient. In the
two new hours, removing the rank recovered 127 beats without an
observed error. The cross-cohort losses support retaining the rank
check in the frozen policy.

## Methods

The comparator is [protected beat reclassification](beat_reclassification.md).
The new offline layer can change a retained V to N or S. It cannot
delete a peak, reverse a previous correction, change a review request
or update its own anchors. Both earlier and later neighbours are used.

### Pre-QRS and rhythm evidence

For each remaining two-lead V with a local normal template, compare
its morphology with original N, S and V calls in the same recording.
Require lead agreement, enough space on both sides, three surrounding
intervals on each side and at least 12 original N anchors for the
earlier QRS template. Keep the candidate out of every neighbour pool.

- Smooth and detrend samples 88 through 25 before R at 360 Hz, about
  244 to 69 ms before the peak. Compare this possible P-wave region
  across both leads. These are waveform similarities. There are no
  independent P-wave annotations here, and overlapping T waves, noise
  and atrial activity can affect the measurements.
- Measure centered QRS shape error on the worse lead. Compare the
  six log RR intervals around R, weighting the two adjacent intervals
  more strongly. The distance sums QRS error, 0.22 times mean pre-QRS
  error, 1.25 times adjacent interval error and 0.45 times surrounding
  interval error. Average the components of the three closest
  neighbours per proposed class within three minutes.
- Estimate uncertainty separately for each proposed class in each
  recording. Sample up to 64 original anchors uniformly by index,
  exclude each anchor from its own comparison and calibrate the
  candidate distance by its empirical rank. Require at least six
  anchor scores and a rank below 0.8. The final score adds neighbour
  dispersion, 0.15 times the normal-template error and 0.20 times
  the rank to the mean distance. Lower scores indicate stronger
  agreement. These scores are not clinical probabilities.
- Require an adequate pre-QRS signal and separation from both competing
  classes. Only the early route can produce S. The other route requires
  a preceding RR above 89% of the local median. Uncertain beats stay V.

### Calibration and evaluation

The [frozen protocol](results/pr-frozen.json) assigns subjects to
development, calibration and evaluation before scoring. Within each
class, use the most confident wrong proposal per development subject.
Require the threshold widened by 10% to remain below those errors.
In the initial design a true V in SVDB record 802 was very similar to
both N and V. Its low score reduced the N threshold to 0.17 and blocked
the entire calibration group's N gains. We added an absolute minimum
distance from the nearest V, and a rhythm stability or N prevalence
check for S. The calibration group was therefore used in development.

After revision there were no remaining eligible wrong proposals in
either development group. The preset caps of 1.10 for N and 0.95 for
S remained active. This procedure offers no distribution-free risk
guarantee. The 95 fit subjects and 43 calibration subjects contributed
57 N and eight S corrections combined.

Commit `6630497` fixed these rules before scoring the held-out
identifiers and the 180–240 minute AF window. The additional 240–300
minute replication uses the same rules. The held-out group comprises
14 Long-Term AF identifiers, 19 SVDB records and 79 European ST-T
subjects across 90 recordings. This separation applies to the new
layer only. Earlier studies used these records. Repeated recordings
and multiple hours from one person are combined before counting
coverage or drawing the 10,000 paired bootstrap samples. The AF
temporal cohort overlaps the historical cohorts.

Coverage counts unique subjects with one or more correct V-to-N or
V-to-S changes relative to the protected QRS validator. Earlier
corrections count toward the baseline. Additional coverage counts
only newly helped subjects. The false V comparison starts after the
earlier beat classifier. Use the same one-to-one 100 ms matching and
annotated interval rule as the parent study. Include all missed
references and restrict unmatched calls to gaps of at most two
seconds between references. Repeat at 150 ms.

## Reproduction

Start with the [previous caches](beat_reclassification.md#audit-and-reproduction)
including validated Long-Term AF prefixes and local European ST-T
files. The new [four-hour](../../configs/pr-af240.json) and
[five-hour](../../configs/pr-af300.json) manifests pin the extended
[Long-Term AF](https://physionet.org/content/ltafdb/1.0.0/) recordings.
Only aggregate and record-level counts are published.

```sh
uv run --locked python -m scripts.pr_cache
uv run --locked --group deep python -m scripts.qv_temporal --rhythm
uv run --locked python -m scripts.qv_cache --rhythm
uv run --locked python -m scripts.pr_cache --db af240
uv run --locked --group deep python -m scripts.qv_temporal --replication
uv run --locked python -m scripts.qv_cache --replication
uv run --locked python -m scripts.pr_replication
uv run --locked python -m scripts.pr_report
uv run --locked python -m pytest -q tests/test_p_rhythm.py
```

The optional `scripts.pr_freeze` module reproduces the development
search after the historical cache and four-hour manifest are ready.
The [record archive](results/pr-records.json) stores the baseline matrix,
prior moves and additional moves by reference class and destination.
Keys 36 and 54 denote matching tolerances in samples. In the
[summary](results/pr-summary.json), the three diagnostic variants
remove the final pre-QRS requirements, temporal checks or rank
adjustment individually. They keep the same neighbours. They do
not measure the effect of deleting an entire input modality.

### Optional offline CSV audit

```sh
uv run --locked --group deep python -m scripts.pv_review signal.csv --leads ECG1 ECG2 --fs 128 --rhythm-audit --output audit.csv
```

Use a new output file and two synchronized leads in mV. The added
columns contain pre-QRS and RR errors, ranks and uncertainty for
each proposed class, followed by `rhythm_decision`. Unsupported
evidence and ineligible scores stay blank. CSV replays of AF 121
at minutes 60–90 and AF 112 at minutes 180–240 reproduced all 8,295
decisions, including one new S correction and 38 new N corrections.
Default CSV output and deployed inference are unchanged.
