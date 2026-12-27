# Review of fusion beats hidden in N

The automatic classifier stays unchanged. No development rule met the
precision requirement for autonomous N-to-F changes. The primary three-model
queue missed every hidden F in SVDB and the two new NSRDB recordings.
An alternative fixed before scoring NSRDB surfaced one of five hidden F in
two requests there. The benefit came from a single patient.

## New records

We inventoried all 18 [MIT-BIH Normal Sinus Rhythm Database recordings](https://physionet.org/content/nsrdb/1.0.0/)
on PhysioNet (George Moody, 1999). Two had uppercase F in the reference
annotations. We used both complete two-lead recordings, 16265 and 16786.
The [inventory](../../configs/residual-nsrdb.json) includes source digests.
Previous studies in this project had not used these records. Selection on
F presence precludes population estimates. The reference labels were not
independently adjudicated here. Cross-database identity cannot be verified.

We read digital samples at 128 Hz and divided by 200 as in the Long-Term
ECG study because gain was unspecified. This is a preprocessing assumption.
The fast detector and comparator reproduced the portable decisions for the
first new AF control. Recording segments were at most one hour, with one
shared review budget across the entire patient. Of eight F references,
five were assigned N, one V and two review by the existing research system.
Only the five N errors were eligible. The primary rule proposed no reviews.
Both the compact and fallback variants surfaced the same reference F in
16265 at zero-based detection 38922. For the fallback, one of two queries
was F. With perfect confirmation overall F recall would move from 0/8 to
1/8. Baseline F precision was undefined because there were no F calls.

The recordings continue for 3.22 and 1.14 hours after their last
annotations. The full replay contained 32,039 unmatched detections among
233,801 events. We repeated the run stopping just after the last annotation
of each recording, preserving earlier block boundaries. This left 257
unmatched detections among 202,018 events. The compact query, fallback
yield and primary result were unchanged. The trimmed run is a sensitivity
analysis on the same people and is excluded from all totals.

We also inventoried 44 unused identifiers from the [Long Term AF Database](https://physionet.org/content/ltafdb/1.0.0/).
None contained uppercase F. We evaluated the first 30 minutes from the
first 16 identifiers in lexicographic order, disjoint from the local data
and two earlier control manifests. The [manifest](../../configs/residual-ltafdb.json)
pins header, annotation and signal prefix hashes. These records measure
workload and unsupported proposals. They provide no F recall estimate.
See Petrutiu, Sahakian and Swiryn, *Europace* 9, 466–470 (2007), and
[PhysioNet](https://doi.org/10.1038/s44360-026-00096-z).

## Requests and potential recoveries

Each cell shows true hidden F in the queue / requests. A fixed queue selects
the top three N detections per patient. The adaptive methods issue zero to
three requests. The queues are alternatives. Adding them to another review
workflow would incur additional work.

| Data | Hidden F | Fixed teacher | Fixed ensemble | Primary adaptive | Compact | Fallback |
|---|---:|---:|---:|---:|---:|---:|
| NSRDB, 2 new records | 5 | 1/6 | 1/6 | 0/0 | 1/1 | 1/2 |
| Long Term AF, 16 new records | 0 | 0/48 | 0/48 | 0/28 | 0/25 | 0/29 |
| SVDB, 78 prior patients | 18 | 2/234 | 1/234 | 0/55 | 0/25 | 2/122 |
| MIT-BIH strict DS2, 21 prior patients | 188 | 3/63 | 4/63 | 3/17 | 4/15 | 4/37 |
| Long-Term ECG, 7 prior patients | 1,491 | 5/21 | 6/21 | 3/12 | 1/9 | 6/16 |

On the 18 new records the compact queue required 26 requests versus 54
for the fixed teacher, a 51.9% reduction with one F in each. Fallback
required 31, a 42.6% reduction. These are counts of proposed reviews.
We did not measure reading time or actual reviewer accuracy. The three
historical cohorts are patient-disjoint from training but have been examined
before. Fallback found 12 hidden F in 175 requests there versus 10 in 318
for the fixed teacher. On SVDB its two hits came from 806 and 875. The
[previous three-slot backlog](temporal_fusion.md) found five F there,
including only one hidden in N. The tasks have different eligibility rules.

A simulated reviewer accepts only reference F. Wrong proposals and Q
matches consume a slot and leave decisions intact. No answers propagate
to other beats. The resulting preservation of N, S and V precision, recall
and F1 and F precision follows from perfect verification. The disabled
automatic rule leaves all calls unchanged. A separate 0.90 confidence
control made four false F calls and one unscored Q across the five cohorts,
with no true F. It lost correct N calls in SVDB, MIT-BIH and Long Term AF.

## Training and selection

1. Reuse 97 development recordings from 54 MIT-BIH DS1 and INCART
   patients and the four grouped folds from the [temporal study](temporal_fusion.md).
   Exclude MIT-BIH 202 because the patient appears as 201 in training.
   Refit the single-scale Transformer four times for held-out predictions
   and six times with pairs of folds excluded. For student validation,
   each soft target excludes both the target patient's fold and the outer
   validation fold. The final student uses ordinary out-of-fold targets.
2. Keep the 32 normalized QRS samples and 16 rhythm and waveform features.
   Add a 32-sample difference from a dominant morphology computed from the
   opposite parity of the recording, a pooled local difference against up
   to eight neighbors either side excluding the beat, and ten statistics
   including a median absolute deviation score. This requires offline context.
3. Fit a two-hidden-layer network with 48 and 16 units to a mixture of
   55% hard F target and 45% teacher score. Draw 128 examples per step
   with fixed class counts and inverse square root patient frequency within
   class. Train for 600 updates. Exclude Q. Controls remove distillation or
   mask residuals. On NSRDB the hard student also found one F in two
   requests. The student without residuals found none in three. The data
   do not establish superiority of distillation.
4. Development eligibility uses held-out weighted N calls as a proxy for
   the complete research comparator. There were 320 F among 195,828 N
   proposals from 18 F-contributing patients. At evaluation use actual
   [metric review](metric_replay.md) N calls. Search 100 absolute and relative
   threshold combinations per ranker. Prioritize patient breadth, hits
   outside 208, total hits and then fewer requests. The mean development
   cap is two requests per patient or one for compact. Only the hard cap
   of three applies to external patients.
5. The [manifest](results/rs-frozen.json) at `534c6d8` froze the original
   study. Primary ranks by the geometric mean of teacher, distilled and
   no-residual scores. Require at least 0.40 and 95% of the patient's peak.
   Compact uses teacher and distilled scores with 0.70 and 95%. None of
   the automatic thresholds made error-free additions in at least two
   development patients other than 208. The 1.01 threshold disables them.
6. After inspecting SVDB, we explored teacher cutoffs of 0.20, 0.30 and
   0.40 when adaptive queues were empty. The fallback uses teacher and
   distilled scores with 0.30 and 95%. If empty and the teacher maximum
   reaches 0.30, retain teacher scores at least 0.20 and half the maximum.
   This variant was committed at `99ccdfc` before NSRDB scoring. Treat its
   earlier results as exploratory. The [full report](results/rs-summary.json)
   includes controls, patient counts, budgets and patient bootstrap intervals.
   The intervals do not account for selection or label errors.

## Reproduction

Replay the archived union of highest-scoring N candidates without raw signals
or PyTorch. Full inference is needed to verify the ranks against all detections.

```sh
uv run --locked python -m scripts.rs_report
uv run --locked python -m pytest -q tests/test_residual_student.py
```

For regeneration, prepare the [temporal caches and checkpoints](temporal_fusion.md#reproduction)
in a separate checkout with the same CPU environment. The two fetch steps
require network access to public PhysioNet files. Keep cached ECGs local.

```sh
uv run --locked --group deep python -m scripts.rs_teacher
uv run --locked --group deep python -m scripts.rs_train
uv run --locked python -m scripts.rs_fetch
uv run --locked --group deep python -m scripts.rs_freeze
uv run --locked --group deep python -m scripts.rs_external
uv run --locked python -m scripts.rs_nsr
uv run --locked --group deep python -m scripts.rs_full 16265 16786
uv run --locked --group deep python -m scripts.rs_full 16265 16786 --trim
uv run --locked --group deep python -m scripts.rs_study svdb mitdb ltdb ltafdb nsrdb nsrdb_trim
uv run --locked python -m scripts.rs_report --write
```

For a single dual-lead recording in mV, choose `residual`, `residual-compact`
or `residual-fallback`. Review only rows with a `fusion_queue_position`.
The uncalibrated `fusion_F_score` reflects the active ranker. Keep the input
and queue identical for verification. The optional CSV must use the header
`peak_360hz,label` and distinct queued peaks. Only an explicit F changes
`fusion_decision`. The user must ensure the labels belong to this recording.

```sh
uv run --locked --group deep python -m scripts.vft_review input.csv --column a --second-column b --fs 128 --temporal-fusion residual-compact --output review.csv
uv run --locked --group deep python -m scripts.vft_review input.csv --column a --second-column b --fs 128 --temporal-fusion residual-compact --fusion-verified labels.csv --output verified.csv
```
