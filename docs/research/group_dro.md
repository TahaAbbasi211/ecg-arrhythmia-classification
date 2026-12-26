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
