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
