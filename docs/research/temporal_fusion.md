# Multiscale temporal review of missed F beats

The automatic recovery rule stayed off. On SVDB the [previous research comparator](metric_replay.md)
still made 15 F calls, all incorrect, and missed all 23 reference F beats.
The frozen review queue surfaced two of those 23 beats for verification.
There is no demonstrated gain in automatic recall. The released HGB model and mobile assets are unchanged.

## Independent patients and training

We used 97 records from 54 MIT-BIH DS1 and INCART patients, with four
patient folds shared across models. Among 237,235 detected beats, 627
matched F in 24 patients. Seven further F references had no detection.
MIT-BIH 208 supplied 370 matched F and three missed F. Dropping this
patient left only 257 matched F. The training targets were N, S, V, F
and unmatched detections. Ten Q matches were excluded from the loss.

* On the first lead, summarize a 96-sample region around the detector peak
  at 360 Hz as 32 normalized samples. Add 16 rhythm and waveform features.
  Estimate a typical morphology from beats near the median RR and a second
  morphology from early or dissimilar beats. Odd positions use even references
  and vice versa. Ten features describe similarities, projection onto the line
  between templates and residuals. These are unlabeled morphology references.
* Attend to the center and 12 neighbors. Use widths 1, 5 and 21 beats with
  offsets of ±1 and ±2 widths at each scale. Clip at recording boundaries.
  Long-Term ECG uses hourly segments and a single review budget across all
  segments per patient. Templates and context include future beats, so this
  is offline analysis. The comparator still uses both leads.
* Use a four-head Transformer with width 32, a skip connection from the
  center, 300 AdamW updates and 96 draws per step. Allocate 36/10/26/16/8
  draws across the five targets. Within each class sample patients uniformly
  in expectation. Weight focal loss by inverse effective class count
  (β = 0.999, γ = 2). Standardize with training-fold statistics.
* Compare two seeds (42, 73), removal of 208, single-scale context,
  removal of template features and ordinary cross-entropy. For the primary
  rank take the minimum F score of the two seeds and the exclusion model.
  The scores are uncalibrated. The [manifest](results/mt-frozen.json)
  records patient lists, checkpoints and out-of-fold results.

Development average precision over all scored detections was 0.1564 for
the consensus, 0.1051 for the full model, 0.0983 for single scale, 0.0921
without prototypes and 0.0878 with cross-entropy. Omitting patient 208 from
the evaluation reduced consensus AP to 0.0625. No rule among 480 combinations
of confidence, morphology projection and residual achieved zero false positives
with F matches in two or more patients other than 208. The frozen threshold
of 1.01 disables automatic relabeling.

## Evaluation

Commit `bf01e43` fixed the models and primary queue before external scoring.
Patients were excluded from training, including MIT-BIH 202 because of
overlap with 201. These cohorts were examined in previous experiments.
Cross-database identity cannot be verified globally. We reconstructed the
prior decisions and checked the full confusion counts, including detector
misses, extra detections, rejections and deferred decisions. Q matches are
excluded from scores but consume a review slot when selected.

| Cohort | Patients | Detections | Automatic F before and after | F precision | F recall |
|---|---:|---:|---:|---:|---:|
| SVDB | 78 | 188,349 | 0 / 23 | 0% | 0% |
| MIT-BIH strict DS2 | 21 | 47,649 | 108 / 387 | 87.80% | 27.91% |
| Long-Term ECG | 7 | 696,327 | 501 / 2,908 | 57.26% | 17.23% |

All automatic decisions remained identical, including N, S and V. In a separate
control, accepting consensus scores ≥0.90 with at most two changes per patient
added four false F calls (one SVDB, one MIT-BIH and two Long-Term ECG), one
unscored Q and zero correct F. This lowered F precision on both MIT-BIH and
Long-Term ECG.

### Manual review simulation

Rank N, V, rejected and deferred beats only. The frozen mixed queue reserves up to
two slots for the highest-ranked deferred calls and one for a V, then fills
the remaining slots by consensus. The post hoc backlog queue keeps the first
five prior referrals in time order and fills any vacancies by the full model.
We also tried reserving only two earlier referrals and compared alternate
rankers after inspecting SVDB. Reference labels simulate a reviewer who
confirms every true F and accepts no false F. No confirmation feeds into the
next score. Every other decision is retained. The preservation of N, S, V
and F precision under this simulation follows from perfect verification.
Real reviewers and their error rates were not evaluated.

| Method | SVDB hits / requests | MIT-BIH | Long-Term ECG |
|---|---:|---:|---:|
| First five prior referrals only | 2 / 53 | 8 / 42 | 6 / 35 |
| Frozen mixed | 2 / 390 | 6 / 105 | 7 / 35 |
| Full model alone | 3 / 390 | 8 / 105 | 9 / 35 |
| Without 208 alone | 2 / 390 | 6 / 105 | 5 / 35 |
| Single scale alone | 3 / 390 | 8 / 105 | 6 / 35 |
| Exploratory backlog + full | 5 / 390 | 9 / 105 | 6 / 35 |
| Exploratory backlog + single scale, first three | 5 / 234 | 5 / 63 | 4 / 21 |

On SVDB, six patients contributed F, including 17 of 23 from record 873.
The baseline missed 18 as N, three as V and two as deferred. The frozen
queue found V errors in 800 and 803, one per patient. Its simulated
F recall reached 8.70% and precision 11.76%. The backlog variant also
retained the two deferred F in 873 and found an N error in 875. Three of
the five gains were outside the largest contributor. Simulated recall
reached 21.74% and precision 25% (5 true and 15 false F calls).
The review yield was only 1.28% at five requests per patient or 2.14%
for the shorter single-scale alternative. No repeatable reduction in
patient dependence has been established.

Patient bootstrap 95% intervals for the SVDB count recovered were 0–5
for the frozen queue and 1–11 for backlog + full (2,000 resamples).
These descriptive intervals ignore post hoc selection. On SVDB, mean AP
among the six patients with eligible F was 0.2655 for full, 0.4149 for
single scale and 0.4071 for cross-entropy. The data do not establish an
advantage for multiscale attention or focal loss. Freeze the shorter
queue and measure workload and reviewer errors on new F-positive patients
before considering adoption.

## Reproduction

The [summary](results/mt-summary.json) includes protected metrics, controls,
budgets 1, 3 and 5, and patient concentration. Replay archived queue unions
and validate splits, model hashes and counts without raw ECGs or PyTorch.
Full-ranking AP is stored per patient and requires full inference to recompute.

```sh
uv run --locked python -m scripts.mt_report
uv run --locked python -m pytest -q tests/test_temporal_fusion.py
```

For regeneration use a separate checkout with local datasets, the
[development prerequisites](p_hybrid.md) and [routing caches](vf_adapt.md).
Use the same CPU environment for all steps. New runs may change hashes.

```sh
uv run --locked --group deep python -m scripts.p_data
uv run --locked --group deep python -m scripts.mt_train prepare full replicate exclude208 single no_proto ce
uv run --locked --group deep python -m scripts.mt_freeze
uv run --locked --group deep python -m scripts.mt_cache svdb mitdb ltdb
uv run --locked --group deep python -m scripts.mt_study svdb mitdb ltdb
uv run --locked python -m scripts.mt_report --write
```

For a single two-lead recording in mV, sort by `fusion_queue_position`
and leave blank positions out. Use `mixed` for the frozen queue or
`backlog` and `backlog-single` for exploratory review. The score alone
does not determine the queue order. Supply a fresh output filename each time.

```sh
uv run --locked --group deep python -m scripts.vft_review input.csv --column a --second-column b --fs 128 --temporal-fusion mixed --output review.csv
uv run --locked --group deep python -m scripts.vft_review input.csv --column a --second-column b --fs 128 --temporal-fusion mixed --fusion-verified labels.csv --output verified.csv
```

The optional file must contain `peak_360hz,label` for distinct queued peaks
from the same input and queue. Accepted labels are N, S, V, F, Q or X.
Only a verified F can override `metric_decision` in `fusion_decision`.
No labels are propagated to other beats.
