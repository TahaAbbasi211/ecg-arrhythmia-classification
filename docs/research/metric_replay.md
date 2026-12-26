# Morphology-aware F/V metric learning and hard-example replay

**Research decision.** Keep the deployed model unchanged. The frozen paired
model improved F ranking on selected SVDB and Long-Term ST candidates but
lost one correct V on Long-Term ECG. A later rule for sparse F calls corrected
one F→V error in the remaining Long-Term ST windows and referred two V→F
errors on SVDB. These are exploratory findings on previously examined cohorts.
The SVDB reviewer still detected zero of 23 reference F beats automatically.

## Data and training

Start from [guarded domain review](domain_review.md). Keep full timelines,
detector matching, earlier decisions, unresolved reviews, misses, extras and Q
exclusions. The training cache contains 32,493 two-lead candidates from
121 contributing development and European ST-T patients. There were 26,181 V
and 593 F examples. Only 34 patients contributed F, including 218 from MIT-BIH
208. Use the same four patient folds for every experiment. Exclude all SVDB,
Long-Term ST (LTSTDB), Long-Term ECG (LTDB), Leipzig and MIT-BIH strict DS2
patients from model training. Record 202 stays excluded because its patient
also appears as 201. Cross-database identity cannot be verified globally.

1. Encode standardized rhythm, original scores, patient template context,
   two-lead QRS morphology and first differences into a 24-dimensional unit
   vector. Fit cosine classification heads for other, V and F. The complete
   recording contributes unlabeled context, so this is an offline experiment.
2. Sample equal expected mass for each class and each contributing patient
   within that class. Only same-class examples from other patients are
   contrastive positives. Give more weight to morphologically similar
   positives and visually similar V/F negatives. Measure similarity by
   the weaker of the two lead-wise centered QRS cosines.
3. Train for 200 updates with 128 draws each. Every 40 updates refresh
   the highest-loss quarter of each training patient and class, rounding up.
   Replay 32 draws per subsequent batch for 5,120 hard draws per fit.
   Neural weights never see evaluation labels. Check portable NumPy
   predictions and embeddings against PyTorch before export.
4. For each potential V/F switch, compare both seed runs with trusted
   opposite-class anchors from that patient. A low-rank V template has
   both ranker scores ≤0.25. An F template has both scores ≥0.70.
   Take at most 256 evenly spaced anchors per class. Require agreement
   in class score, embedding cosine, waveform match and ranker support.

The [frozen manifest](results/mr-frozen.json) records model hashes, patient
folds and the thresholds. For the original selector, choose error-free
candidate switches on out-of-fold development scores, maximizing patient
breadth and then gains outside the largest contributor. Limit changes to
three per direction per patient. This screening uses eligible original
calls before the full upstream review. The development counts are proxy
selection counts. Only two training patients supported the V-to-F rule
and one supported the reverse rule.

## Frozen comparison

Commit `f9c7a0d` fixed both seed models, controls and thresholds before
evaluation. Commit `4fedf94` records the first replay. The pooled out-of-fold
average precision for F versus V was 0.421 for seed 42, 0.239 for seed 73
and 0.406 for their mean. With seed 42 it was 0.335 without replay,
0.242 without patient balancing, 0.455 without morphology weighting of
the contrastive loss and 0.357 with classification alone. The comparison
shows substantial seed sensitivity and no consistent benefit of every term.

For external ranking, compare the previous domain score with the average
conditional F score of the two metric models. Include only unchanged
original V or F calls with usable synchronized leads and F or V reference.
Compute average precision within patients containing both classes, then
average patients equally. This measures a restricted ranking problem.
The next section uses all reference beats for decision metrics.

| Cohort | Patients with both labels | F in candidate pool | Domain AP | Paired AP |
|---|---:|---:|---:|---:|
| SVDB | 3 | 3 | 0.778 | 0.833 |
| LTSTDB first | 0 | 0 | undefined | undefined |
| LTSTDB enriched | 15 | 33 | 0.855 | 0.855 |
| LTSTDB remaining | 9 | 223 | 0.644 | 0.855 |
| MIT-BIH strict | 3 | 140 | 0.407 | 0.510 |
| Leipzig F-positive | 5 | 86 | 0.576 | 0.558 |
| Long-Term ECG | 6 | 746 | 0.322 | 0.387 |

The primary threshold changed no SVDB or LTSTDB calls. On Long-Term ECG it
recovered two F and lost one correct V. Lowering thresholds cost two correct
SVDB V calls. Neither selector satisfied the protection requirement.

## Exploratory revision

After inspecting errors, we trained two additional encoders without the
29 columns describing upstream predictions, ranks and patient context.
They retain morphology and rhythm. The revised policy at `a646050` applies
only with one to three eligible automatic F calls, avoiding dense ambiguous
clusters. It uses no database names or patient IDs. All prior abstentions
and changed decisions stay fixed.

* For a V call, require consensus F scores ≥0.70, embedding support ≥0.60,
  both prior rankers ≥0.80, F shape match ≥0.925, a margin ≥0.05 and
  competing V shape match below 0.90.
* For an F call with V shape match ≥0.90 and a margin ≥0.20, require
  both additional V scores ≥0.50 and embedding support ≥0.75 for direct V
  assignment. Otherwise refer the call to review. Referral never earns a
  correct classification.

| Full timeline | Patients | F support | V→F before → after | F→V before → after | Corrected | Referred |
|---|---:|---:|---:|---:|---:|---:|
| SVDB | 78 | 23 | 8 → 6 | 3 → 3 | 0 | 2 |
| LTSTDB first | 80 | 5 | 0 → 0 | 0 → 0 | 0 | 0 |
| LTSTDB enriched | 32 | 71 | 1 → 1 | 24 → 24 | 0 | 0 |
| LTSTDB remaining | 19 | 521 | 60 → 60 | 111 → 110 | 1 | 0 |
| MIT-BIH strict | 21 | 387 | 13 → 13 | 32 → 32 | 0 | 0 |
| Leipzig F-positive | 10 | 160 | 2 → 2 | 62 → 62 | 0 | 0 |
| Leipzig controls | 29 | 0 | 0 → 0 | 0 → 0 | 0 | 0 |
| Long-Term ECG | 7 | 2908 | 154 → 154 | 248 → 248 | 0 | 0 |

SVDB referrals came from 804 and 859. Automatic F precision and recall
stayed at zero. In the LTSTDB remaining arm, s3075 contributed the only
correction. F precision rose from 59.26% to 59.47% and recall from 21.50%
to 21.69%. The three LTSTDB arms overlap in patients and are reported
separately. No correct V or F was lost under the revision. N and S
predictions were identical. V precision, recall and F1 never fell.

The paired 95% patient bootstrap intervals for fewer automatic confusions
were 0–5 on SVDB and 0–3 on LTSTDB remaining (2,000 replicates).
These intervals omit the effect of revising the selector after inspection.
The gains do not establish improvement in new patients. An additional
[negative-control replay](temporal_review.md) on 28 ST Change records and
two disjoint Long Term AF groups of 12 and 16 records made no changes.
Those 56 records contain no F references in the scored intervals.

## Reproduction

The [complete report](results/mr-summary.json) includes protected-class
metrics, all controls, referral counts and per-arm uncertainty. Reproduce
from committed checkpoints and decision logs without raw ECGs or PyTorch.

```sh
uv run --locked python -m scripts.mr_report
uv run --locked python -m pytest -q tests/test_replay_metric.py
```

For full regeneration, prepare the [domain training archive](domain_review.md#reproduction)
and [additional control caches](temporal_review.md#reproduction) first.
Use the same Python environment for training and export. Retraining in
another environment may produce different model hashes.

```sh
uv run --locked --group deep python -m scripts.mr_train full replicate no_replay no_balance no_shape ce_only blind42 blind73
uv run --locked --group deep python -m scripts.mr_freeze
uv run --locked --group deep python -m scripts.mr_study svdb ltstdb leipzig mitdb ltdb
uv run --locked --group deep python -m scripts.mr_controls
uv run --locked python -m scripts.mr_report --write
```

For one dual-lead recording in mV, provide the source sampling frequency
and a fresh output filename. The prior research checkpoints are required.

```sh
uv run --locked --group deep python -m scripts.vft_review input.csv --column lead1 --second-column lead2 --fs 128 --metric-review --output review.csv
```

Compare `domain_decision` with `metric_decision`. The uncalibrated
`metric_F_rank` ranks eligible candidates only. A value of 1 in
`metric_refer` marks a new referral. The CSV replay on SVDB 804 reproduced
the single F-to-review change at zero-based detection 327 of 2,830.
