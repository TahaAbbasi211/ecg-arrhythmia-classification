# Sequential review of possible fusion beats

## Protocol locked before replay

Compare against the same frozen parent and suffixes as [few-shot learning](few_shot.md).
Use the first fifth of detector candidates per patient and evaluation arm for review.
Skip three candidates, then score the rest, including missed and extra events. The
evaluation simulates a reviewer by revealing a single matched reference label at a
time. Every request costs one, including Q and unmatched X. Each strategy follows
one nested sequence with checkpoints at 5, 10 and 15 or earlier exhaustion.

Two boosted F rankers use 150 and 278 features. The second excludes MIT-BIH 208.
Four held-out patient folds supply development scores and frozen meta-encoder
features. Refit the rankers for external replay. Active sampling combines Gini
uncertainty of an uncalibrated F score, ranker disagreement, waveform diversity
and high F scores. Each answer updates local similarity scores. Compare against
greedy sampling, uncertainty with diversity, and a single seeded random order.

Require reviewed N and F. A single semi-supervised update shifts their prototype
means by 25% toward at most 16 unreviewed examples each, gated by score and
agreement with the reviewed examples. Only reviewed waveforms anchor shape matching.
The verified-only control reuses exactly the active requests. No query labels or
query beats enter the sampling loop. The parent features use offline recording
statistics and final selection ranks the suffix in batch.

Of 320 shared threshold settings, 160 recovered F at 15 with zero incorrect changes
at all three development budgets. Maximize patients helped at 15, recovered beats
outside the largest contributor, patient-budget pairs helped, then total recoveries
and lexicographic thresholds. Require minimum F cosine 0.75, margin 0.30 across
four encoders, both-lead waveform similarity 0.90 and contrast to N of 0.05.
Change at most three prior N per patient and arm. Primary analysis uses 15 requests.
Also report the previous thresholds and an uncapped 15-request sensitivity analysis.
Reject promotion on any loss in protected N, S or V metrics. No production changes.

## What the replay showed

The initial rule in commit `aa32cdf`
recovered six extra development F at every budget, from only two patients. The
15-request primary result was negative. It recovered no extra external F and
changed one previous N prediction on a true V to a false F in Long-Term ECG.
Ten requests produced two such errors. Five requests recovered two F there.
No other external source changed with this rule. The frozen results remain
available under [results](results) as `al-<source>.json`.

We then explored matching the same reviewed F waveform in each encoder and
requiring a shape advantage over V as well as N. The development-selected
thresholds of 0.60, 0, 0.85 and 0.05 lost one correct N in the first LTSTDB
arm at five requests and two in the remaining arm at both higher budgets.
We rejected that version. See `al-follow-<source>.json`.

A final exploratory comparison in `al-guard-<source>.json` requires agreement
between the verified-only and semi-supervised scores at the same query beat.
It uses the minimum of each feature before ranking. We checked the two
earlier gates and an intermediate setting of 0.60, 0.10, 0.90 and 0.05.
The intermediate setting had the most development recoveries at five requests
and tied both other settings at ten and fifteen. All three are archived.
The follow-ups reuse the exact same requested labels as the initial study.

### Intermediate consensus results

The table shows extra true F and extra false F relative to the unchanged
pre-adaptation comparator. A request buys one label across all classes.
Every patient used exactly the indicated budget, including patients with
no F in the scored segment. The last column counts patients with both N
and F verified at five requests.

| Source | Baseline F detected | 5 true / false | 10 true / false | 15 true / false | Eligible at 5 |
|---|---:|---:|---:|---:|---:|
| Development | 66/472 | 7 / 0 | 6 / 0 | 6 / 0 | 10/54 |
| MIT-BIH strict | 122/284 | 4 / 0 | 3 / 0 | 3 / 0 | 2/21 |
| European ST-T | 65/320 | 3 / 0 | 3 / 0 | 2 / 0 | 3/79 |
| SVDB | 2/21 | 0 / 0 | 0 / 0 | 0 / 0 | 2/78 |
| Long-Term ECG | 1017/2511 | 6 / 0 | 6 / 2 | 7 / 3 | 3/7 |
| LTSTDB first | 0/3 | 0 / 0 | 0 / 0 | 0 / 0 | 2/80 |
| LTSTDB enriched | 19/60 | 0 / 0 | 0 / 0 | 0 / 0 | 5/32 |
| LTSTDB remaining | 195/403 | 0 / 0 | 3 / 0 | 6 / 0 | 9/19 |

At these three operating points, no patient lost a correct N and S and V
prediction columns stayed identical. N precision, recall and F1 never fell.
The extra false F at higher budgets were true V previously predicted N.
These errors still matter even though V recall and precision were unchanged.
With five requests, F precision rose from 64.21% to 64.95% on MIT-BIH, from
11.80% to 12.27% on European ST-T and from 40.02% to 40.16% on Long-Term ECG.

Five requests helped two MIT-BIH patients, one European ST-T patient and two
Long-Term ECG patients. Removing the largest contributor in each source leaves
one, zero and three extra F respectively. Each paired 95% patient bootstrap
interval for the five-request recall difference includes zero. At 15 requests,
three Long-Term ECG patients contributed seven F and three patients contributed
six in the remaining LTSTDB arm. Their respective recall differences were
+0.28 and +1.49 percentage points with descriptive intervals of [0.16, 1.22]
and [0, 6.78]. The previous one-pass 15-request comparator recovered three in
that LTSTDB arm from one person and none in Long-Term ECG.

## What contributed

The matched controls in `al-controls-<source>.json` use the same intermediate
thresholds. With the same reviewed examples, verified-only, semi-supervised
and consensus scoring gave the same aggregate true and false changes per arm
at each budget. For example, at five requests the two MIT-BIH patients
contributed 32 additional pseudo-N and 16 pseudo-F to the update. The aggregate
scores provide no evidence for an incremental benefit from self-training.

| Five reviews per patient | MIT-BIH | European ST-T | Long-Term ECG | LTSTDB remaining |
|---|---:|---:|---:|---:|
| Hybrid active, true / false | 4 / 0 | 3 / 0 | 6 / 0 | 0 / 0 |
| Greedy | 3 / 0 | 0 / 0 | 6 / 2 | 2 / 1 |
| Uncertainty with diversity | 0 / 0 | 0 / 0 | 5 / 0 | 3 / 2 |
| Uniform, seed 42 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

At five reviews the uncertainty-only strategy lost two correct N on the remaining
LTSTDB arm. Uniform sampling found one extra F on the enriched LTSTDB arm.
None improved SVDB or the first LTSTDB arm. These controls describe individual
policies and one random draw. They do not establish superiority across seeds.

## Interpretation

Five reviews are the most promising low-cost option for a future independent
evaluation. Freeze that choice before examining any new cases. Report both
the number of people screened and the number whose suffixes improve. Each
of the 79 European ST-T patients used five requests, costing 395 reviews for
three additional F in a single patient. Precision there remained low.

Study subjects were held out of training by project identifiers. The four
development folds group 54 patients and add 11 SDDB groups for training.
MIT-BIH excludes 202 because of 201 in training. Source databases lack a
shared patient key. These cohorts were previously inspected and labels came
from archived annotations. There was no prospective reviewer study. The
LTSTDB arms overlap in patients, with enriched and remaining windows selected
using F counts. Keep their results separate. The offline ordering and signal
normalization limitations in the [preceding study](few_shot.md) still apply.
The confidence intervals do not account for exploratory model selection.
No model was promoted to production.

## Reproduction and review

The audit works from archived JSON without ECG data or Torch.

```sh
uv run --locked python -m scripts.al_report
```

For regeneration, start in a separate checkout with the [few-shot caches and
checkpoints](few_shot.md#reproduction), the training feature store and SDDB
inputs. Rebuilding writes research reports, models and temporary caches.

```sh
uv run --locked --group deep python -m scripts.al_cache
uv run --locked --group deep python -m scripts.al_train
uv run --locked --group deep python -m scripts.al_study freeze
uv run --locked --group deep python -m scripts.al_study mitdb edb svdb ltdb ltstdb
uv run --locked --group deep python -m scripts.al_follow development mitdb edb svdb ltdb ltstdb
uv run --locked --group deep python -m scripts.al_follow --guard development mitdb edb svdb ltdb ltstdb
uv run --locked --group deep python -m scripts.al_follow --controls development mitdb edb svdb ltdb ltstdb
```

To review one recording with two synchronized mV signals, use the source
sampling rate. Omit `--active-consensus` to reproduce the initial centroid rule.
Choose 5, 10 or 15 as the total annotation budget.

```sh
uv run --locked --group deep python -m scripts.vft_review input.csv --column MLII --second-column V1 --fs 360 --active-budget 5 --active-consensus --output step0.csv
uv run --locked --group deep python -m scripts.vft_review input.csv --column MLII --second-column V1 --fs 360 --active-budget 5 --active-consensus --support verified.csv --output step1.csv
```

Append one answer at a time to a CSV with header `peak_360hz,label` in request
order. Use the resampled peak with `request_review=1` and one of N, S, V, F,
Q or X. Repeat the second command with a fresh output name after each answer.
Out-of-order answers are rejected. The decision column stays blank until the
budget is spent or no candidate remains. Only suffix rows receive decisions.
Without both N and F, those rows retain the prior comparator. On MIT-BIH 213
all 3,248 event rows agreed with cached evaluation at each completed budget.
The CSV command handles one recording. Cohort evaluation can join multiple
recordings by patient.
