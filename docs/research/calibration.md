# Calibration experiment
Fit a fixed HGB on DS1 folds three and four, optimize a temperature on fold two, evaluate on fold one. Exclude F from probability diagnostics because the model has three supported outputs. Apply [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) to raw logits via log probabilities. The fitted temperature was 1.725.

| Estimate | Multiclass Brier | Log loss | Top-label ECE |
|---|---:|---:|---:|
| Raw |0.01788|0.04945|0.00656|
| Scaled |0.02486|0.06427|0.03151|

![Reliability plot](results/reliability.svg)

[Ten equal-width bins and per-patient results](results/calibration.json) include classwise ECE. Each nonempty bin records count, mean estimate and observed fraction. All three aggregate measures worsened. No calibration parameters ship with the model.
