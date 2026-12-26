# Patient diversity, Group DRO and morphology clustering

## Frozen evaluation plan

This offline research stage compares against the [previous two-lead rule](multilead.md) on the same
detected events. The first 54 patients are MIT-BIH DS1 and INCART. Add all eligible SDDB blocks as
training data only. SDDB is retired as a test source. Use patient-disjoint out-of-fold predictions on
the original 54 for rule development. Keep MIT-BIH strict DS2, European ST-T and LTSTDB out of
training and threshold selection. They have been examined in earlier research. These are retrospective
replays. Identity linkage across public datasets cannot be guaranteed.

Use only previously normal calls, two valid leads and source rates of at least 180 Hz. Require
the lower of two seeds to score at least 0.90 in both training populations (with and without 208),
and at least 0.95 in one. Also require a score of 0.95 without clustering, previous cross-lead
agreement at 0.75 and primary template distance of 0.07. Rank by the minimum across all four
scores and cap changes at three per recording or ten-minute block. These thresholds were chosen
after exploring development predictions including the exclusion analysis. Scores are uncalibrated.
For 208 itself, its ordinary held-out fold already excludes 208. The two populations are identical
on that fold. All exclusion checks hold the older parent pipeline fixed.

Require extra true F without loss in N, S or V precision, recall or F1. Assess each arm separately
and report gains outside the largest contributor. Retain the previous classifier if gains are isolated
or any protected metric falls. Use the same event accounting and paired patient bootstrap, including
missed beats and previous referrals. Keep LTSTDB first, enriched and remaining arms separate because
they share patients and the latter two were selected using reference F counts. The top-three ranking
is a hypothetical review workload and is excluded from automatic results.

## Training and controls

We used 40 fits across eight configurations (four patient folds and one refit for each).
All 11 eligible SDDB record groups stayed on the training side, including F-enriched blocks.
Their 126,154 examples increased the refit population from 237,212 to 363,366 valid beats.
There were 875 detected F beats from 34 patient groups, up from 24 groups. Missing, flat,
or duplicate channels are excluded from training. Missed references still count during evaluation.

* Represent each beat by 150 rhythm and morphology features, plus 128 values from the two
  downsampled QRS waveforms and residuals. Use eight weighted K-means centers fitted on training F
  beats alone. Each F-positive patient has equal total clustering weight. Append the eight distances
  and standardize within the training fold. One refit cluster contained only one beat. Cluster
  assignments are sampling aids and do not establish clinical subtypes.
* Assign each class a fixed sampling mass (N 56%, S 4%, V 16%, F 20%, unmatched 4%). Within each
  class start halfway between equal patient mass and square-root beat frequency. Split each patient's
  F allocation equally across observed clusters. Group DRO updates patient weights within each class
  by exponentiating excess loss each epoch. Four pseudo-observations shrink noisy estimates to
  the class mean. Mix the adversarial distribution equally with the initial allocation.
* The [training logs](results/dro-full.json) record counts, held-out identifiers, group loss
  and maximum patient share. In the seed 42 refit the largest expected share of F draws went
  from 9.60% to 8.48%. This measures exposure during training. Dependence at inference requires separate testing.
  We used two independent seeds, a control with fixed group weights, a control without
  clustering or prototype distances, and a control without SDDB. We separately refit both
  seeds and the unclustered model after excluding MIT-BIH 208.

| Development ranking among eligible N calls | F average precision |
|---|---:|
| [Full, seed 42](results/dro-full.json) | 0.1140 |
| [Full, seed 73](results/dro-replicate.json) | 0.1041 |
| [Fixed group weights](results/dro-erm.json) | 0.3496 |
| [Without clustering](results/dro-unclustered.json) | 0.2399 |
| [Without SDDB](results/dro-original.json) | 0.0700 |

The fixed-weight control ranked better. These comparisons do not support claiming an incremental
benefit from the adversary or clustering. The [exclusion](results/dro-exclude.json) and
[second exclusion seed](results/dro-exclude73.json) scored 0.0124 and 0.0103 on a different
population with just 90 eligible F instead of 245. The prevalence change confounds direct AP comparisons.

## Results and decision

Commit `799c3ba` fixed the primary rule before replay. The development result was 97/634
versus 90/634 with zero lost N across 54 patients. Four patients gained, with four of the seven
additional F outside 208. Without a cap, 16 of 20 extra F came from 208. The cap reduces the
influence of bursts on the count. It does not show generalization to more patients.

The primary rule failed the N constraint. The table shows correct F calls over all reference F
and lost correct N calls. S and V predictions stayed identical for every patient. The
**confirmed** and **dual support** columns are exploratory follow-ups designed after inspecting
the primary replay. Both retained the original cap.

| Cohort | Previous F | Primary F | N lost, primary | Confirmed F | Dual support F |
|---|---:|---:|---:|---:|---:|
| [Development](results/dro-development.json) | 90/634 | 97/634 | 0 | 96/634 | 96/634 |
| [MIT-BIH strict DS2](results/dro-mitdb.json) | 160/387 | 161/387 | 0 | 161/387 | 163/387 |
| [European ST-T](results/dro-edb.json) | 69/354 | 69/354 | 10 | 69/354 | 69/354 |
| [LTSTDB first](results/dro-ltstdb.json) | 0/5 | 0/5 | 2 | 0/5 | 0/5 |
| LTSTDB enriched | 24/71 | 25/71 | 0 | 24/71 | 24/71 |
| LTSTDB remaining | 251/521 | 252/521 | 2 | 251/521 | 251/521 |

The first LTSTDB arm also gained one false F on an unmatched detection. The two LTSTDB gains
came from the same patient, s3076. No protected-class losses occurred for **confirmed**.
**Dual support** lost three correct N on [development](results/dro-followup-development.json)
and none externally. No low-rate cohort was rescored. The rule abstains below 180 Hz.

[Confirmed](results/dro-support-mitdb.json) requires the primary decision plus local evidence.
Accept either a recording with at least 1% prior F and 5% prior V, or a normalized neighbor margin
of at least 0.20 toward three previous F calls versus three confident N calls. Dual support
extends that check to candidates from the exclusion-only and unclustered paths. The exploratory
comparison was defined in `76c1c2f`. We also tested a shared F neighbor with cosine similarity
of at least 0.95 across both leads. [This extension](results/dro-shape-ltstdb.json) lost a
correct N in the first LTSTDB arm.

**Dependence remains unresolved.** All additional strict DS2 detections came from patient 213.
The confirmed gain was 0.26 percentage points in pooled F recall and 0.046 points in patient-mean
recall across F-positive patients. The paired 95% bootstrap interval for the pooled change was
0 to +0.275 points (1,998 valid draws out of 2,000). The interval excludes model selection uncertainty.
Removing 208 only from development scoring left four extra primary detections across three patients.
Using exclusively models refit without 208, including the unclustered check, yielded no additional
F on those 53 patients. This sensitivity check keeps the previous stage and thresholds fixed.

Keep production unchanged. Confirmation requires new F-positive patients unseen in the entire
research process. Reserve them before the next experiment and report gains after removing the
largest contributor. Do not select additional thresholds using these replays.

## Reproduction

Start from the [two-lead inputs and checkpoints](multilead.md#reproduction), the previous
European ST-T replay caches and Python 3.12 with CPU PyTorch 2.15.0. Use a separate checkout
to regenerate reports. The first command runs on the committed results alone.

```sh
uv run --locked python -m scripts.dro_report
uv run --locked --group deep python -m scripts.dro_data sddb
uv run --locked --group deep python -m scripts.dro_data mitdb
uv run --locked --group deep python -m scripts.dro_data edb
uv run --locked --group deep python -m scripts.dro_data ltstdb
uv run --locked --group deep python -m scripts.dro_train full replicate erm unclustered original exclude exclude73 exclude_plain
uv run --locked --group deep python -m scripts.dro_freeze
uv run --locked --group deep python -m scripts.dro_evaluate mitdb edb ltstdb
uv run --locked --group deep python -m scripts.dro_freeze --exploratory
uv run --locked --group deep python -m scripts.dro_evaluate --exploratory mitdb edb ltstdb
uv run --locked --group deep python -m scripts.dro_evaluate --morphology mitdb edb ltstdb
uv run --locked python -m scripts.dro_report
```

The cache is under the system temporary directory in `biovanta-mlf/diverse`.
Checkpoints are local to `runs/`. For a CSV with synchronized leads in mV use a new output path
and the actual sampling rate. The four decision columns are research variants. The final score
is the lower of the four clustered model scores on eligible N calls.

```sh
uv run --locked --group deep python -m scripts.vft_review input.csv --column MLII --second-column V1 --fs 360 --group-dro --output review.csv
```

On MIT-BIH 213 the CSV path matched cached replay for all four extra decision columns
on 3,248 events. All 2,814 reported scores agreed exactly.
