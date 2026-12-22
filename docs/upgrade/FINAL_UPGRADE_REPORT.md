# BioVanta ECG engineering handoff
**4.1.0-dev+6 remains a development build.** The offline Android and Streamlit apps use the original 163,323-byte HGB 3.1 and DSP 3.2. No model was promoted. The [audit](BASELINE_AUDIT.md), [measurements](EXPERIMENT_LOG.md) and [verification record](VALIDATION_REPORT.md) cover reproducibility, local tests and recovery from failures.

The conventional matrix was reproduced exactly. Across the 21 subjects absent from training, matched macro F1 was 0.704 (95% patient interval 0.655–0.830) and full macro F1 was 0.693. S recall was 0.128. On 78 external recordings matched macro F1 was 0.720 and full macro F1 was 0.679. See [evaluation](../evaluation.md). Research use only.

The main additions are a validated dataset cache, separated legacy dependencies, nested grouped selection, uncertainty and noise reports, signed tree effects, local report export, a buffered simulator and experimental neural models. Results do not support replacing the deployment engine. The revised heuristic still rates some severely corrupted inputs as acceptable. The CNN results are short development runs with no independent external test. Neither sensor behavior nor mobile resource usage has been validated.

Next verify the debug build on hardware, especially Persian PDF layout and cancellation during long recordings. Then prioritize S errors, independent quality labels, multi-fold neural experiments and a fresh evaluation population. No release or production change is authorized by this report.
