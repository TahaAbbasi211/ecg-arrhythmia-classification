# Contrastive V/F classification across patients

## Study design

The earlier [CNN and Transformer](vf_sequence.md) increased V beats labeled F on SVDB and long-term ECG. Both cohorts informed this question. All five replay cohorts have been examined before. Treat results as retrospective. Compare the new classifier against the prior hybrid and independently against the five-class research classifier that supplies its inputs. The deployed N/S/V classifier remains separate.

The primary endpoint is total V labeled F plus F labeled V. Seek reductions on SVDB and long-term ECG against both comparators. Inspect both directions, F precision and recall and full V and F F1. Require identical N and S predictions and metrics for every unit. Check strict MIT-BIH DS2, European ST-T and a Long Term AF negative control for regressions. Use the same detector, alignment, recording blocks, full denominators and exclusions as the earlier study. The strict split excludes patient overlap through the repository mapping. Identity across sources cannot be independently established.

## Training

The [encoder](../../src/vf_contrast.py) has 15,837 parameters. It combines two convolutional layers over the 96-sample oriented waveform and residual with 68 timing and morphology descriptors and their 68 recording-relative counterparts. Additional normalization subtracts the recording median and divides by the interquartile range divided by 1.349, with a floor of 5% of the absolute median plus 0.0001. Apply inverse hyperbolic sine and clip at ±5. Each recording or long-term block uses only its own unlabeled signal. This offline method uses future context. Fit the subsequent global means and scales only on training centers.

Use [four patient-held-out folds](../../scripts/vfc_train.py) over the 54 DS1 and INCART development subjects and refit on all development subjects. Only matched V and F train the model. The two complete fits use seeds [42](results/vfc-full.json) and [73](results/vfc-replicate.json). Each runs ten epochs with 4,096 sampled centers per epoch and batches of 128. Use the earlier patient and class weighting, gain and noise augmentation, AdamW at 0.002 with weight decay 0.01 and gradient norm clipping at one.

- Add supervised contrastive loss at weight 0.12 and temperature 0.15 to binary cross entropy. The normalized 24-dimensional embeddings use same-class positives from other patients and all opposite-class negatives. Skip anchors without a valid positive.
- After epochs 2, 5 and 8 score only the training V examples with the current network. Allocate half the V sampling mass to their highest-scoring decile. The other half covers all training V. These scores are in-sample training signals.
- Repeat seed 42 without [additional local normalization](results/vfc-global_only.json), without [mining](results/vfc-random_only.json) and without [contrastive loss](results/vfc-bce_only.json), changing one factor at a time. The first control retains the original recording-local waveform preprocessing.

## Frozen decisions

The [selector](../../scripts/vfc_freeze.py) searched 49 limit pairs on development predictions only. Add the parent log F/V ratio to each network logit. Both networks must support a switch. For pooled predictions and again excluding record 208 from scoring, reject any increase in either error direction or any loss in V or F F1. Maximize the smaller absolute reduction in errors, then the sum and the width of the unchanged region. This is model selection, not an unbiased nested estimate.

The [frozen rule](results/vfc-frozen.json) requires both scores at or below 0.025 for F to V or at or above 0.85 for V to F. On disagreement retain the five-class label. No other changes are possible. Score each individual model at these same limits. Two secondary controls disable V to F changes, one also lowers the F to V cutoff to 0.005. Keep all variants fixed across cohorts.

[Development](results/vfc-development.json) errors fell from 489 to 441, with 48 fewer V labeled F and unchanged F labeled V. Excluding 208 from scoring gave 287 to 239. The previous hybrid made 422 errors on development. The new primary rule was chosen for cross-patient agreement, with the two target cohorts reserved for replay.
