# Distinguishing V from F with a 1D CNN and Transformer

## Comparison

The baseline is the largest score of the [five-class research model](vf_guard.md) on each classified detection, before peak confirmation. The production N/S/V model has no F output. The sequence model may swap V and F only. It leaves N, S and X calls untouched, including any F beats misclassified into those categories. The [earlier fusion study](fusion.md) used the same five-way comparator for its review flags. No deployment assets are involved.

The primary endpoint is the sum of V labeled F and F labeled V, with each direction reported separately. Require no change to any N or S decision, including per recording, and inspect precision, recall and F1. Also report full V and F metrics to expose changes involving other reference classes. Include missed beats as false negatives and unmatched events as false positives. Q is ignored. Rows of the saved six-by-six matrices use N, S, V, F, excluded Q and unmatched. Columns use N, S, V, F, X and missed. Average precision is conditional on both a V/F reference and a V/F baseline decision.

## Patient separation and models

Use the original 54 development patients in four disjoint folds. Detector-centered waveforms, RR values and unlabeled templates are local to each recording or block. Only matched V and F centers in the training folds supply targets or scaling statistics. Their neighboring beats need no labels. Within each class sample beats with replacement in proportion to the inverse square root of that patient's class count. Assign V and F sampling masses of 0.72 and 0.28. Use 6,144 centers per epoch, eight epochs, 128 centers per batch, AdamW with learning rate 0.002 and weight decay 0.01, gradient clipping at one and gain and noise augmentation. Counts and evaluations always refer to original examples.

The [network](../../src/vf_sequence.py) encodes 96 samples per beat at 360 Hz in two channels, an oriented normalized waveform and its residual from the recording median. Three convolutional layers use 12, 16 and 16 output channels. Each token combines 64 convolutional values with 49 standardized morphology and rhythm descriptors. A 32-dimensional Transformer layer with four heads, a 64-unit feedforward sublayer and learned positions attends to three preceding and three following detections plus the center. Boundary tokens are masked. Sequences never cross recording or block boundaries. Use is offline.

Compare a [CNN without attention](results/vft-cnn.json) with two Transformer runs at seeds [42](results/vft-sequence.json) and [73](results/vft-replicate.json). Both architectures share the current beat descriptors, including interval and recording context. The primary score averages the two Transformer outputs. The CNN is scored with its own limits and again with the hybrid limits. All scores are uncalibrated.

## Selection

A secondary unanimity rule only accepts changes proposed by both Transformer runs and the CNN, each at its own development limits. All other cases retain the parent label.

The [selector](../../scripts/vft_freeze.py) adds a weighted five-class log F/V score ratio to the network logit. A high combined score switches a V to F and a low one switches an F to V. Keep the parent label in between. Search fixed grids of lower limits, upper limits and parent weights. In the pooled development predictions and a sensitivity analysis excluding record 208 from scoring, reject settings that increase either directional error count or decrease V or F F1. Maximize the smaller relative reduction in pair errors, then summed reductions, pooled F F1 and the gap between thresholds. The zero-change setting is available. Report selection results as optimistic because they use the same held-out predictions for selection and scoring.

[Replay](../../scripts/vft_evaluate.py) uses strict DS2, SVDB, European ST-T, long-term ECG and a 72-hour Long Term AF negative control. These are previously examined cohorts outside training. Only strict DS2 explicitly excludes known shared subjects with DS1. Identity across databases is unverified. Use paired resampling of whole patients on strict DS2 and European ST-T and whole records elsewhere. Percentile intervals from 2,000 draws describe fixed predictions. Omit resamples without the relevant reference class when estimating F1 differences. No F recall estimate is possible on Long Term AF.
