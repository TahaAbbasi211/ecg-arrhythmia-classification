# Separating S from V with patient-specific pre-QRS clusters

The offline extension to the [rhythm audit](p_rhythm.md) recovered five
S beats previously labeled V in three of 78 SVDB recordings. No other
predictions changed in the four-fold replay. The gains were small and
concentrated. The safeguards were revised after inspecting earlier SVDB
errors, so the results are exploratory. The deployed model is unchanged.

## SVDB results

Each recording was scored once with its ID excluded from fitting and
threshold calibration for this layer. Sorted SVDB IDs were assigned to
four groups by index modulo four. In each rotation two groups supplied
training examples, one supplied calibration examples and one was scored.
Other datasets retained their original split. Record IDs serve as patient
identifiers in SVDB. Matching uses 100 ms and includes missed references
and extra detections.

| Measure | Previous rhythm audit | Guarded contrastive model |
| --- | ---: | ---: |
| S classified as V | 1,086 | 1,081 |
| V classified as S | 425 | 425 |
| S precision | 74.4723% | 74.4891% |
| S recall | 46.2781% | 46.3191% |
| S F1 | 57.0836% | 57.1197% |
| V precision | 84.8725% | 84.9169% |
| V recall | 81.7057% | 81.7057% |
| N F1 | 97.3247% | 97.3247% |
| F correctly classified | 0 / 23 | 0 / 23 |

All 8,124 correct V calls out of 9,943 reference V beats were preserved.
The model corrected two S beats in 848, one in 890 and two in 892.
Removing either largest contributor leaves three corrections. Two folds
had no gains. The relative reduction in S classified as V was 0.46%.
Its descriptive 95% percentile interval was 0.00–1.37% from 10,000 paired
resamples of 78 recording IDs with replacement, seed 42. Each draw uses
the ratio of total corrections to total baseline errors. The interval
conditions on the fitted models and omits uncertainty from rule selection.

| Four-fold comparison | S recovered | Records helped | Wrong changes | Gain excluding largest contributor |
| --- | ---: | ---: | ---: | ---: |
| Binary loss only, adaptive boundary | 2 | 2 | 0 | 1 |
| Contrastive loss, fixed cutoff | 5 | 3 | 0 | 3 |
| Contrastive loss, adaptive boundary | 5 | 3 | 0 | 3 |

The fixed variant retains local features and eligibility checks. It drops
the adaptive score penalty and recalibrates the cutoff. The SVDB replay
provides no evidence of an incremental gain from that penalty. A reduction
in dependence on individual patients remains unconfirmed.

## What changes a decision

Only retained peaks originally called V and still called V after the
rhythm audit can change to S. No peaks move or disappear. The offline
procedure uses both earlier and later beats from the same recording.

1. Extract detrended two-lead segments at samples −88 through −25
   relative to the peak at 360 Hz. This region is a proxy for P morphology
   and can include other activity. There is no verified P delineation.
   Require at least 24 eligible original N and eight original S predictions.
   Apply deterministic spherical k-means separately to each bank of
   normalized segments, with up to six clusters and at least three members
   per retained cluster. No reference labels enter the patient templates.
2. Combine 44 features covering cluster distance, dispersion and mass,
   QRS similarity, RR patterns and competing V neighbours. Exclude the
   query from its neighbours. Allow a common shift of up to 16 samples
   across leads for template matching only.
3. Train three encoders with seeds 13, 43 and 83 for 400 AdamW steps each.
   Each batch draws 160 examples with equal patient weight within reference
   strata and sampling masses of 50% S, 30% V and 20% other. Two tanh layers
   of width 32 and 12 produce normalized embeddings. The loss combines
   binary cross-entropy on five times the cosine score with a contrastive
   term weighted by 0.6. For each eligible S, compare the average similarity
   to S from other patients with the closest non-S in the batch using a
   margin of 0.30. The binary control uses the same sampling and architecture.
4. Subtract the ensemble standard deviation from the mean score. Raise
   the required evidence for diffuse or distant S clusters, atypical S
   timing and coupling close to the recording's N pattern. Set the cutoff
   to the larger of 0.32 and the highest incorrect eligible score in either
   development group plus 0.035. Allow up to six changes per window.
   These limits are empirical.

## Revision history and controls

Commit `2751ac3` fixed the initial weights and cutoffs using 95 fit and
43 calibration subjects, including 40 and 19 SVDB IDs respectively.
The initial adaptive cutoff was 0.329017. Among 112 historical evaluation
subjects the initial policy recovered 12 S beats but introduced 11 errors,
including eight true V and three N. In the 19 SVDB evaluation recordings
it recovered seven S while misclassifying one V in 892 and three N in 852.

Commit `672885f` added a minimum coupling of 0.55 times the local median.
When at least 2.5% of nearby calls are V, the sum of normalized RR intervals
must be below 1.90, S cluster distance below 0.20 and S template RR error
below 0.10. These checks were set before the sixth AF hour and INCART
controls. Historical results after this revision include design feedback.

| Single frozen model, 100 ms | S called V before | After | S recovered | True V lost |
| --- | ---: | ---: | ---: | ---: |
| Historical evaluation, 112 subjects | 601 | 593 | 8 | 0 |
| SVDB subset of those subjects, 19 IDs | 223 | 219 | 4 | 0 |
| Long-Term AF, minutes 300–360, 56 subjects | 272 | 271 | 1 | 0 |
| INCART, 75 recordings from 32 patients | 0 | 0 | 0 | 0 |

The AF correction was in 104. All 3,099 correct V calls were preserved.
The initial policy would have lost six V beats here. The binary and fixed
controls made no corrections. This is a new time block from previously
seen patients. INCART contributed no fitting or calibration data to this
layer and was used in earlier upstream work. It retained 19,693 correct V
calls and had no target errors to recover.

Across all 756 windows, including development data and repeated patients,
the guarded single model made 31 correct S changes and no wrong changes
at both 100 and 150 ms. At 100 ms it retained 47,827 correct V calls.
No window lost N or F performance. The single model recovered nine S
in seven SVDB recordings when development IDs were included. This count
overlaps the four-fold analysis. The cap did not change those results.

Record 852 still contains 110 S beats classified as V. The next experiment
should test P timing relative to QRS and overlap with the preceding T wave,
then evaluate a frozen rule on new patients with confirmed S and V beats.

## Reproduction

Start with the [rhythm caches](p_rhythm.md#reproduction) and verified
local [INCART files](../../configs/incartdb.json). Use a scratch checkout
for retraining since the training scripts overwrite archived parameters.
The two training commands can be skipped when using the stored models
and rotations. Keep raw signals and caches local.

```sh
uv run --locked python -m scripts.svc_cache
uv run --locked --group deep python -m scripts.svc_train
uv run --locked --group deep python -m scripts.svc_folds
uv run --locked --group deep python -m scripts.qv_temporal --clusters
uv run --locked python -m scripts.svc_controls af360
uv run --locked --group deep python -m scripts.svc_controls incartdb
uv run --locked python -m scripts.svc_report
uv run --locked --group deep python -m pytest -q tests/test_sv_clusters.py
```

The [summary](results/svc-summary.json) includes paired metrics, controls
and source hashes. The [window archive](results/svc-records.json) stores
baseline confusion matrices and changes by reference class at 36 and 54
samples. The [original weights](results/svc-frozen.json) and
[rotations](results/svc-rotations.json) include the patient assignments.

For an optional audit, provide two synchronized leads in mV and a new
output file. The example uses a sampling rate of 128 Hz.

```sh
uv run --locked --group deep python -m scripts.pv_review signal.csv --leads ECG1 ECG2 --fs 128 --sv-audit --output audit.csv
```

This adds S cluster distance, width, mass, the adjusted score and the
decision to the rhythm audit. CSV replay matched all 9,733 decisions in
SVDB 848, 852 and 892. Default CSV output remains unchanged.
