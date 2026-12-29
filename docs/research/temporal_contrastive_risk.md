# Temporal contrastive learning and patient-specific calibration

The [multi-view baseline](multi_view_morphology.md) left 46 reference
S beats called V in SVDB 852. A revised research rule recovered six
in that recording and ten more across four other patients. Across
the two layers, six distinct patients in the 222-group cohort received
a correct change, up from three.

**The original locked policies failed the no-error criterion.** The
revised decisions and calibration blend are exploratory. We inspected
historical errors from the held groups and 852 before choosing them.
The six new recording intervals contained no eligible S errors. New
patients with verified S errors are still needed to test transfer.
The deployed classifier and its decision thresholds remain unchanged.

## Partitions and training

We preserved canonical group IDs across records. The 401 groups
comprised 95 for encoder training, 42 for probability calibration,
41 for the selective cutoff, 222 for evaluation and SVDB 852 for
diagnosis of residual errors. The last two sets were excluded from
the new fits. The calibration and cutoff groups came from splitting
the prior calibration set, so upstream models have already used those
patients. Historical cohorts have also informed previous studies.

* For each retained beat, use ten surrounding RR intervals, two
  rhythm-scale features and eight neighbouring predictions. Mask
  the center decision. Local timing votes compare coupling and
  return intervals before and after the anchor. All operations are
  offline and use future context.
* Train on 60,362 examples from the 95 development groups. Include
  residual candidates and a capped sample per class and window.
  The three classes represent S, V and all other outcomes including
  unmatched detections. Sample classes equally, give extra weight
  to residual candidates and reduce the contribution of large groups.
* A 36–48–16 network with tanh and unit-normalized output learns from
  jittered pairs. Positives are the paired view and examples of the
  same class from other patients. Different classes supply negatives.
  Optimize supervised contrastive loss at temperature 0.18 plus
  three-class cross-entropy over 800 updates, with seed 1604.
* The temporal calibration control augments the prior log odds with
  the encoder S log odds. The adaptive model also uses within-record
  similarity votes, rhythm agreement, estimated S/V prevalence and
  a smoothed recording-level offset and slope interaction. Reference
  labels are unavailable at inference. The anchor is excluded from
  its own vote. Adaptation is recalculated in each recording window.
  Patient-balanced logistic fitting used 6,999 candidates from 40
  calibration groups, including 387 S.
* Risk scores combine the adaptive probability, encoder and patient
  support, neighbour agreement and a penalty for past/future disagreement.
  The risk split supplied 19,536 candidates from 37 groups. Compute
  one maximum non-S score per group, with zero for empty groups.
  At nominal alpha 0.025 the rank was 41 of 41. The maximum was
  0.889585, above the development floor of 0.864789. Only a strictly
  larger score triggered the locked policy. The data reuse and
  domain differences limit any interpretation as a risk guarantee.

## Error review and revised decisions

Commit `cdc430d` froze the original scores and rules before evaluation.
The pooled policy recovered five S in two held groups and incorrectly
changed one N in Long-Term AF 03. The secondary SVDB hypothesis
recovered no S in 852 and incorrectly changed two N there. The archive
preserves both controls as `locked` and `recurrent`.

Commit `073715d` fixed a subsequent revision before evaluating the
partial final hours. The [revised rule](../../src/tcr_guard.py)
uses stronger within-patient agreement or concurrent QRS and joint
neighbour evidence. A separate SVDB route requires at least 40 similar
S predictions, bilateral timing agreement, early coupling, a long
return interval and encoder support. It was designed after observing
852. The revised routes replace the original cutoff and have no
validated risk bound. Only baseline V candidates can change to S.

| Cohort | Groups | Windows | S called V before → after | Correct changes | Patients helped |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical held cohort | 222 | 833 | 470 → 460 | 10 | 4 |
| Same cohort excluding s3077 | 221 | 830 | 371 → 364 | 7 | 3 |
| Held SVDB | 18 | 18 | 74 → 74 | 0 | 0 |
| LTSTDB | 80 | 258 | 156 → 153 | 3 | 1 |
| SVDB 852 diagnostic | 1 | 1 | 46 → 40 | 6 | 1 |
| Full historical archive including development | 401 | 1,518 | 2,540 → 2,521 | 19 | 7 |
| New partial hours from returning groups | 6 | 6 | 0 → 0 | 0 | 0 |

Rows overlap. The held comparison had 78,887 residual candidates in
176 groups. Only 46 groups had any eligible S errors. Long-Term AF
03, 05 and 100 gained four, one and two correct changes. LTSTDB s3077
gained three. The preceding layer had helped s3077, SVDB 844 and 892.
All ten additional held changes came from the original 691 windows.
No additional corrections occurred in the 70 previously reserved hours.

At both 100 and 150 ms matching tolerances, every revised change was a
reference S. No N, V or F beat changed incorrectly. There were no
measured class regressions by patient or window. Held S precision
rose from 52.252% to 52.277%, recall from 54.372% to 54.427% and
V precision from 81.269% to 81.277%. V recall remained 92.024%.

All six 852 corrections came from the repeated timing route at 360 Hz
samples 335301, 341776, 378394, 398950, 449529 and 465596. The mixed
S probabilities ranged from 0.146 to 0.271. These low scores and the
absence of recoveries in the other 18 SVDB patients argue for review
before any operational use. Tightening the continuous consensus
cutoffs by 0.025 retained three recoveries in 852 and seven in the
held cohort. Loosening them by 0.025 incorrectly changed one N in 852
and two V elsewhere in the archive.

## Calibration by patient

Each comparison uses the exact same residual beats. We pool windows
within patient and give each patient equal weight. Pooled expected
calibration error (ECE) combines the patient-weighted counts in ten
bins before taking absolute gaps. Mean patient ECE takes the absolute
gaps separately for each patient. Opposite errors can cancel in the
pooled calculation.

| Held probability model | Brier | Log loss | Pooled ECE | Mean patient ECE | Groups with lower Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior multi-view score | 0.04088 | 0.14179 | 0.01889 | 0.06711 | — |
| Global recalibration | 0.04053 | 0.14425 | 0.03481 | 0.08161 | 27 |
| Temporal control | 0.03950 | 0.14150 | 0.03125 | 0.08048 | 30 |
| Adaptive | 0.04410 | 0.16467 | 0.03808 | 0.06776 | 125 |
| Exploratory blend | 0.04010 | 0.14023 | 0.01422 | 0.06875 | 111 |
| Quarter adaptive sensitivity | 0.04055 | 0.14149 | 0.01883 | 0.06650 | 127 |

The adaptive score alone deteriorated on average despite helping many
groups. The exploratory blend uses half prior and half adaptive for
SVDB. Elsewhere it uses 70% prior, 20% adaptive and 10% temporal.
The decision score still uses the adaptive output directly. After
reviewing these results, we also measured a 75% prior and 25% adaptive
blend across all groups as a sensitivity check only.

* The exploratory blend lowered Brier in 111 groups and raised it in
  65. Patient ECE improved in 113 but its mean increased. In 10,000
  paired patient bootstrap draws, 95% intervals for mean changes were
  −0.00397 to +0.00148 for Brier and −0.00280 to +0.00674 for patient
  ECE. These intervals omit selection uncertainty.
* With at least ten candidates per group, 78 of 117 groups improved
  Brier, but mean Brier increased by 0.00048. The largest apparent
  improvement came from SVDB 844 with a single residual candidate.
  With at least 100 candidates, 42 of 53 improved and mean Brier fell
  by 0.00012. Sparse groups make individual calibration estimates noisy.
* In 852 the blend lowered Brier from 0.46422 to 0.40765 and ECE
  from 0.49627 to 0.46355 across 90 candidates. The adaptive score
  alone gave 0.36547 Brier and 0.41834 ECE. On the other 17 SVDB
  groups with candidates the blend lowered Brier from 0.05924 to
  0.05092 but increased pooled ECE from 0.05811 to 0.06270.

## Temporal check and reproduction

All partial final hours of the six locally available long recordings
in the prior temporal check supplied 188 minutes. Each starts at the
last complete-hour boundary. Source hashes and non-overlap with prior
windows are checked. The six intervals supplied 428 candidates and no
S called V. No changes were made. This tests abstention only. A request
for additional LTSTDB segments returned HTTP 403. No fresh patient
validation is claimed.

Start from the [multi-view caches](multi_view_morphology.md#reproduction).
Keep raw ECG, derived arrays and audit CSVs local. Rebuild in a scratch
checkout with the locked training dependencies.

```sh
uv run --locked python -m scripts.tcr_cache
uv run --locked --group deep python -m scripts.tcr_encoder
uv run --locked python -m scripts.tcr_train
uv run --locked --group deep python -m scripts.tcr_tail
uv run --locked python -m scripts.tcr_report
uv run --locked python -m scripts.tcr_sensitivity
uv run --locked python -m pytest -q tests/test_tcr.py
uv run --locked --group deep python -m scripts.tcr_review signal.csv --leads A B --fs 128 --patient svdb-852 --output audit.csv
```

Supply the recording's lead names, sampling rate and canonical group ID.
The audit refuses fitting, calibration and risk IDs. It writes the
original and secondary flags separately from the exploratory decision.
Replay matched all 2,670 positions and prior labels, plus scores, flags
and routes on all 90 remaining candidates in 852.

Review the [encoder](results/tcr-encoder.json), [calibration and risk
split](results/tcr-frozen.json), [window counts](results/tcr-records.json),
[patient scores](results/tcr-summary.json) and [coverage and small-group
sensitivity](results/tcr-sensitivity.json).
