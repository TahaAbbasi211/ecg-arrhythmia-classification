# Few-shot F recovery for an incoming patient

## Prespecified evaluation

This is offline research. Compare against the previous [confirmed Group DRO rule](group_dro.md)
on the same evaluation suffix. On 128 Hz sources the comparator retains the established low-rate
labels. Evaluate the new two-lead rule at 128 Hz separately as an extension of the earlier protocol.
The source cohorts have been inspected before. All test patients are held out of encoder training
by the project identifiers. There is no universal identity key across databases.

Order recordings within each patient by record identifier and then by block start. This is a
deterministic order, without a guarantee of chronology across separate recordings. Reserve the
first floor(n/5) detections for calibration and skip three more before scoring. The inputs include
offline block templates computed without labels, including later beats. For LTSTDB, construct each
sampling arm separately, with separate calibration and no transfer between arms. The enriched
and remaining windows were selected using reference F counts. Never pool them with the first
ten minutes or count the same person in separate arms as independent evidence.

Use the first available valid examples of N, V and F up to the shot limit for each class. Calibration
simulates a reviewed prefix. Finding those examples can require examining far more than 15 beats.
No query labels enter feature extraction, support selection, or adaptation. Patients without
a usable N and F example retain the comparator on every query. Never use an F support beat as a
true positive. All scored beats, missed references, extras and referrals retain their original
accounting. Assign unmatched references at the split by the midpoint between the surrounding
detection times. Reconcile prefix, gap and query against the complete previous matrix per patient.

The primary rule uses at most five shots per class, with one and three as controls. Only previous
N predictions can become F. Protect S and V exactly. Require no lost correct N and no drop in
precision, recall or F1 for protected classes. Evaluate one, three and five shots at the same
cutoffs. Report the supervised control, two seeds with and without 208, removal of waveform
confirmation, waveform-only matching and removal of the three-intervention patient cap.

Choose the thresholds on development folds only. Reject any false change. Maximize the number
of beneficiaries, then gains outside the largest contributor, then total gains, then the
lexicographically greatest threshold tuple. Use paired patient bootstrap intervals. Check how
many gains remain after excluding the largest contributor. Retain the previous classifier if
the gains depend on isolated patients or any protected metric falls.

## Model and calibration

Commit `2f9a41d` fixed the primary analysis before external scoring. The refit uses the 65 training
groups from the preceding study. Of these, 26 had at least two eligible detections in each of
N, V and F and contributed episodes. Training-only normalization also uses the other groups.
Draw patients uniformly, form support and query sets from disjoint detections, and repeat examples
within a role if necessary. Each fit uses 400 batches of eight episodes with one, three or five
shots per class. During training, the encoder learns to place each query near the normalized
mean embedding of its support class. A secondary classifier adds a class prediction loss. The
supervised control trains only this classifier and encoder with the same patient sampling.

The 278 inputs combine two-lead waveform patches, residuals, morphology and rhythm. Each model
maps these to a 32-dimensional unit vector. The primary decision requires agreement across seeds
42 and 73, each trained with and without patient 208. The two exclusion fits omit 208 from
normalization and optimization of the new encoder. They share the original parent decisions.

The [frozen thresholds](results/shot-frozen.json) came from 140 error-free settings out of 625
on development. Each encoder requires F cosine similarity of at least 0.60 and a margin of
at least 0.30 over the closest competing N or V prototype. When V support is missing only N
competes. Require a verified F waveform with similarity of at least 0.95 on both leads, and a
0.05 lead over the closest supported N waveform. Cap interventions at three per patient per arm.
The [control replays](results/shot-development.json) were checked after correcting ablation
ranking to remove omitted inputs from both ranking and thresholding. The frozen rule, primary
predictions, comparators and paired intervals remained identical.

## Results

The denominator includes only the evaluation suffix. These recall values cannot be compared
directly to whole-record results from older studies. The supported column counts groups with
at least one usable verified N and F in the prefix. All remaining groups are still scored.

| Patient groups | Supported / all | Previous F | Five-shot F | Extra F | Correct N lost |
|---|---:|---:|---:|---:|---:|
| [Development](results/shot-development.json) | 13/54 | 66/472 | 72/472 | 6 | 0 |
| [Strict MIT-BIH DS2](results/shot-mitdb.json) | 3/21 | 122/284 | 122/284 | 0 | 0 |
| [European ST-T](results/shot-edb.json) | 7/79 | 65/320 | 65/320 | 0 | 0 |
| [SVDB](results/shot-svdb.json) | 2/78 | 2/21 | 2/21 | 0 | 0 |
| [Long-Term ECG](results/shot-ltdb.json) | 5/7 | 1,017/2,511 | 1,023/2,511 | 6 | 0 |
| [LTSTDB first](results/shot-ltstdb.json) | 2/80 | 0/3 | 0/3 | 0 | 0 |
| LTSTDB enriched | 5/32 | 19/60 | 19/60 | 0 | 0 |
| LTSTDB remaining F-positive blocks | 11/19 | 195/403 | 200/403 | 5 | 0 |

**Protected classes.** The primary model retained N recall and preserved every existing S and V
prediction. No patient lost precision, recall or F1 on N, S or V. A true V on Long-Term ECG 14184
previously called N became a false F. The V miss persisted. F precision rose from 40.02% to
40.15% on Long-Term ECG and from 47.22% to 47.85% on the remaining LTSTDB blocks.

**Patient dependence.** Long-Term ECG records 14134 and 15814 each gained three F.
LTSTDB patients s2010 and s2057 gained three and two. Dropping the largest contributor in
each arm leaves three and two extra F respectively. Patient-mean F recall across groups with
F in the suffix increased by 0.095 and 3.98 percentage points. The paired 95% bootstrap
intervals for pooled recall changes were 0 to +0.37 and 0 to +6.02 percentage points. Both
include zero. No gain appeared in the unselected first LTSTDB blocks. In SVDB none of the
21 query F occurred in a group with usable F support. These are exploratory retrospective
results, with no evidence of broad generalization to patients without verified examples.

The two models trained without 208 together recovered seven F across three Long-Term ECG
groups and five across two LTSTDB groups, with the same V miss and no lost N. Excluding
208 from development scoring left three recoveries on INCART group 32. The uncapped primary
control recovered 88 additional Long-Term ECG beats, 84 from one person. In the remaining
LTSTDB blocks it recovered 32, with 30 from one person and two additional false F calls.
Removing the cap would increase dependence on a few recordings. The supervised control
sometimes recovered more F but lost two correct N in development. The data do not establish
a separate benefit from episodic learning alone.

## Practical annotation budget

The [limited review simulation](results/shot-follow-ltdb.json) requests at most eight previous F,
three V and four N detections, spaced within the prefix and selected before reading annotations.
An [alternative selection](results/shot-active-ltdb.json) diversifies embeddings and includes
unusual N calls close to predicted F. Both strategies use at most 15 reviewed detections per group.
The limited budget yielded no extra Long-Term ECG F and only three in the
[remaining LTSTDB blocks](results/shot-follow-ltstdb.json), all from one patient. Both strategies
preserved protected classes externally. Treating predicted labels as verified support lost
correct N in Long-Term ECG and European ST-T. Keep the existing production model unchanged.

## Reproduction

Use the [Group DRO](group_dro.md#reproduction) inputs, checkpoints and local caches, plus
the archived SVDB and Long-Term ECG detector and routing caches. Regenerate in a separate
checkout. The audit command works without PyTorch, checkpoints or ECG data.

```sh
uv run --locked python -m scripts.shot_report
uv run --locked --group deep python -m scripts.shot_cache svdb
uv run --locked --group deep python -m scripts.shot_cache ltdb
uv run --locked --group deep python -m scripts.shot_data development mitdb edb svdb ltdb ltstdb
uv run --locked --group deep python -m scripts.shot_train meta replicate supervised exclude exclude73
uv run --locked --group deep python -m scripts.shot_study freeze
uv run --locked --group deep python -m scripts.shot_study mitdb edb svdb ltdb ltstdb
uv run --locked --group deep python -m scripts.shot_study --followup development mitdb edb svdb ltdb ltstdb
uv run --locked --group deep python -m scripts.shot_study --active development mitdb edb svdb ltdb ltstdb
```

For offline review use two synchronized ECG columns in mV and the actual sampling frequency.
Use different output filenames. The first run flags suggested early annotations. The second takes
a CSV with the exact header `peak_360hz,label`, one reviewed peak per row and at most 15 rows.
Use the resampled peak indices from the first output. Allowed labels are N, S, V, F, Q and X.
Only N, V and F enter the prototypes. No annotation is inferred from the query.

```sh
uv run --locked --group deep python -m scripts.vft_review input.csv --column MLII --second-column V1 --fs 360 --few-shot --output candidates.csv
uv run --locked --group deep python -m scripts.vft_review input.csv --column MLII --second-column V1 --fs 360 --support verified.csv --output review.csv
```

The few-shot column stays blank for calibration and gap rows. With insufficient support it
copies the confirmed research comparator on the query. A check on MIT-BIH 213 reproduced
all 3,248 event rows including 649 prefix detections and 15 review requests. The CSV tool
operates on one recording at a time. The cohort evaluator can join several recordings for a patient.
