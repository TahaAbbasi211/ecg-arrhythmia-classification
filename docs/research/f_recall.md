# Recovering missed F beats from N predictions

## Protocol fixed before replay

Compare against [masked pretraining and selective review](vf_ssl.md) using the same offline detections and seven decision columns. The primary endpoint is full F recall. Require nondecreasing precision, recall and F1 for N, S and V in each cohort. Also inspect every unit for lost N. Only N can change to F. This preserves S and V, all previous F calls and review decisions by construction. N recall must be measured. One wrong switch of a true N fails that constraint even when rounding hides the loss. No deployment change.

### Training

The [network](../../src/f_recall.py) embeds twelve consecutive eight-sample patches of a 96-sample region around the detector peak. Each patch includes normalized waveform, deviation from a recording-local template, slope and three measures of local residual or gradient size. Learned position vectors and a query from rhythm and morphology features determine the attention weights.

Train the shared representation to detect F, classify N/S/V/F/unmatched and predict standardized QRS width and two template distances. The latter targets are derived input features, so the regression objective acts as a regularizer. Combine weighted binary cross-entropy, 0.6 times five-class cross-entropy and 0.2 times smooth L1. Weight true F by three and true N by two in the binary loss. Class sampling masses are 0.52, 0.04, 0.16, 0.24 and 0.04 with inverse square-root patient frequency within class. Exclude Q from fitting. Mine difficult N examples after epochs three and seven. Train for ten epochs with 6,144 sampled windows per epoch. Each [fit](../../scripts/frec_train.py) uses four patient-disjoint development folds and a final refit, with scaling and mining confined to training. Compare seeds 42 and 73 and three seed 42 controls with uniform pooling, binary training alone or unit loss weights.

### Frozen selection

Score each N by the minimum F score across both heads and both seeds. In each block compare the three nearest retained F examples against the three nearest N examples with scores below 0.01 in 102 locally standardized features. Require at least three examples of each kind. Compare the difference in mean distances (N minus F) divided by their sum. Candidates never enter their own support. Templates may use later beats in the same block.

The [selector](../../scripts/frec_freeze.py) searched 210 combinations. Require at least one recovered F and zero non-F changes on development. Maximize the number of patients benefiting, recoveries outside the largest contributor, total recoveries and then stricter thresholds. The [frozen rule](results/frec-frozen.json) requires score at least 0.25, neighbor margin at least 0.20 and normalized QRS residual RMS at least 0.08. Keep decisions below 180 Hz fixed given prior lower-rate regressions. Evaluate an unrestricted control. All comparisons use the existing detector and a fixed split.

[Development](results/frec-development.json) included 255 reference F beats called N. Of 110 feasible rules the selected rule recovered ten across three patients. Full F recall increased from 80/634 to 90/634. Five recoveries remained after excluding MIT-BIH 208 from scoring. The development folds informed design and selection. External patients were excluded from fitting, but the cohorts have been analyzed in prior experiments. No fresh confirmatory sample is claimed.


## Exploratory support gate

After seeing the DS2 and European ST-T results, compare a separate combination without changing the frozen rule. In a block with at least 1% retained F and 5% V predictions, allow the union of single-task and primary recoveries. Otherwise require the existing strict control, which raises score and margin floors to 0.75 and 0.30. A corroboration control requires both the single-task and loose multi-task proposal for additional changes. A second control uses the union without a support gate. All three retain the 180 Hz guard. These are exploratory comparisons because the replay influenced the design.
