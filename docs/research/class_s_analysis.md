# What the S errors look like
Four-fold DS1 predictions with fixed weights yielded 473 S→N, 97 S→V, 711 false S and 373 true S. The median previous-to-local RR ratio for S→N was 0.971, compared with 0.735 for true S. Missed S beats often lacked a strong prematurity cue. Median QRS correlation was high in both groups (0.990 and 0.991). These are associations. The regional features do not establish P-wave visibility.

![Median score examples](results/s-errors.svg)

[Development errors](results/errors.json) include annotation subtypes, recording matrices, example reference indices and quartiles for weighted S score, relative previous RR, P-region correlation and QRS correlation, in that order. In the [historical-model rerun](results/A.json), record 232 alone supplied 1,381 of 1,825 matched S references, including 1,332 predicted N. Sustained rhythms may shift both local timing and the recording template. The record was retained and was never used to choose new features.

The [N/S follow-up](s_specialist.md) uses actual detector windows, checks all V decisions and tests both complete and bounded replacement of the N/S decision.
