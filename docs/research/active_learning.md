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
