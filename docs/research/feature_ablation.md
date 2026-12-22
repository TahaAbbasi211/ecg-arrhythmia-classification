# Feature ablation
[Paired four-fold DS1 experiment](results/classical.json) using annotation centers, fixed weights and 100 boosting rounds.

| Features | Macro F1 | S F1 | V F1 |
|---|---:|---:|---:|
| v3, 84 |0.734|0.368|0.856|
| First 66, removing template and P/T |0.648|0.365|0.627|
| Experimental 89 |0.727|0.376|0.829|

The five experimental columns are relative RR over 61 beats, rolling absolute deviation relative to median, relative acceleration, normalized maximal QRS slope and normalized deviation from a 31-beat local P-region median. The latter samples every fifth point. The small S gain coincided with lower V and overall F1. Retain the 84-column schema. No repeat of the [rejected two-pass template](../v3.2_upgrade_report.md). Neither approach establishes a clean normal template in a recording dominated by another morphology.
