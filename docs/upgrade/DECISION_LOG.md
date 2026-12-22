# Decisions before testing
Keep existing production model, weights, feature order, DSP and no calibration frozen. No holdout-driven changes. Rank development candidates by pooled N/S/V macro F1, examine S recall, precision, F1, N/V degradation and patient spread. Require repeatable grouped improvement, bounded cost, deployment parity and external review before promotion. Reject release promotion on a single split. Keep clinical use out of scope.

## Decisions after measurement

| Investigation | Decision and evidence |
|---|---|
| Patient independence | Preserve A for historical comparison. Exclude 202 in B to remove overlap with 201. Retain the difficult 232 record. |
| Class S and features | Keep 84 inputs and existing multipliers. Five extra features reduced grouped macro F1 despite a small S gain. |
| Signal conditioning | REJECTED AFTER EXPERIMENT. Local RMS normalization lost a matched peak on each sample. |
| Quality | Use a warning only. Severe corruption can pass the heuristic. Preserve all events in evaluation. |
| Temperature scaling | REJECTED AFTER EXPERIMENT. Both held-out Brier score and ECE increased. |
| Neural candidates | Keep for research. Single-fold CPU experiments failed to match refit HGB. |
| INT8 head | REJECTED AFTER EXPERIMENT. File size increased and 23 validation labels changed. |
| Release | Keep 4.1.0-dev+6. Require device verification before considering a release. |

See the [experiment log](EXPERIMENT_LOG.md) for quantitative evidence.

## S follow-up before testing B and D

Use a binary N/S specialist on every detected, classifiable beat except predictions of V. Rank by the lower full S F1 across pooled four-fold and five-fold DS1 predictions, breaking ties by mean full S F1 then fewer models. Require improved S F1, nondecreasing S recall and nondecreasing precision, recall and F1 for N and V in matched and full counts. Use identical gates on the 21 held-out patients and on all 78 external records separately. Compare against frozen deployed HGB on B and D. Report regressions and keep deployment unchanged if either fails. B and D were previously studied and cannot stand in for prospective data.

Freeze [the DS1 winner](../../configs/s-specialist.json) and [artifact fingerprint](../research/results/s-freeze.json) before scoring. No model or threshold selection from B or D.

## Bounded second opinion, frozen before INCART evaluation

Reject full N/S substitution. Despite improved SVDB estimates it failed the primary B gate. Do not select or retest alternatives against B or D. Fix the two rhythm forests and assess a restricted HGB decision adjustment using four outer and three fresh inner DS1 folds. Nested selection covers the decision bounds only. Prior DS1 feature and family exploration remains a source of optimism.

The [nested result](../research/results/s-nested.json) sets the final weighted S/(N+S) bounds at 0.05 and 0.95 and the rhythm threshold at 0.50. The V mask stays fixed. Use the original deployed HGB and frozen numeric forests on lead II of every INCART record once. Group all recordings of a patient before resampling. Use the same pooled N/V precision, recall and F1 gates, with S F1 improvement and no S recall loss in matched and full counts. No app promotion from this secondary study.

## Secondary analysis frozen during INCART acquisition

The nested bounds showed small full N precision losses under leave-one-out refits. A [DS1-only screen](../research/results/s-robust.json) selected the best minimum full S F1 across the 65- and 100-round leave-one-out refits and four-fold refits with all constraints enforced. Freeze 0.01, 0.95 and 0.50 as a separate exploratory comparison before any INCART scores are available. The primary frozen comparison remains unchanged. Report both regardless of outcome, with no INCART-based selection. No further B or D comparisons.

## P-region and CNN follow-up before European ST-T scoring

INCART was evaluated previously and now joins DS1 as development data. Use all 54 development subjects, with all recordings from one patient in the same partition. Retire DS2 and SVDB from selection. Hold out the entire European ST-T database for a single comparison. Prepare detector windows and verify file checksums while training, with no EDB annotation decoding or outcome review until freeze.

Use three primary options with RR and pre-QRS waveforms. Compare the two-seed full hybrid, CNN with timing only in the auxiliary branch and their three-network average. Select for the largest minimum full S F1 gain on DS1 and INCART separately, then the average gain. Both sources must pass the original S recall and N/V constraints for matched and full counts. DS1 comparisons use cross-fitted reference models. INCART uses the original MIT-BIH reference. The grid and morphology guard were explored on development data, so selected development metrics are optimistic.

Freeze the [three-network choice](../research/results/p-frozen.json) and [operating points](../research/results/p-selection.json). Also report the two tree controls as exploratory secondary comparisons because of their development gains. Apply exactly the same constraints on EDB. No threshold adjustments, exclusions by outcome or release from one external study. Keep current mobile assets.
