# Evaluation commands
Run from the repository root. Read the [metric definitions](research/evaluation_protocol.md) before comparing scores.

| Command after uv run python -m | Purpose |
|---|---|
| scripts.evaluate | Frozen [A](research/results/A.csv), [B](research/results/B.csv) and [D](research/results/D.csv) reports. Requires MIT-BIH and SVDB. |
| scripts.grouped | [C](research/results/C.json) development selection. Requires MIT-BIH. |
| scripts.robustness | Example perturbations and all annotated noise records. Requires MIT-BIH and NSTDB. |
| scripts.quality | Quality distributions on DS1, noise inputs and samples. |
| scripts.benchmark | Desktop timing, memory and classifier parity on repeated sample 100. |
| scripts.stream | Buffered replay comparison using sample 100. |

JSON and CSV reports are written under docs/research/results. Reproduction may update tracked measurements. Keep a separate run directory or checkout for comparisons. [External validation](research/external_validation.md) includes all SVDB records. [Independent results](research/patient_independent_results.md) retain record 232.
