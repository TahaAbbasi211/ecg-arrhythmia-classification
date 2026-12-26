# Multi-resolution V/F training and domain generalization

## Protocol

The [previous mixture](vf_moe.md) required a deterministic guard on 128 Hz data. Keep that comparator and ask whether a new verifier can reduce V labeled F plus F labeled V, particularly on SVDB and long-term ECG. Report both directions, V and F metrics, and the negative control. Require identical N and S decisions and metrics per unit. Evaluate the original mixture on the same detector blocks before applying the verifier. These five previously examined cohorts are outside training. Identity across sources is unverified. Only the strict MIT-BIH split explicitly excludes known shared subjects with DS1.

### Signals and grouping

[Training](../../scripts/vfr_train.py) reuses the four patient folds of DS1 and INCART. The 54 development subjects include 47 with matched V or F centers, supplying 23,548 V and 627 F. Fifty subjects have at least one matched center or eligible call. Score the union of those centers and the five-class V/F calls. Only matched V and F contribute to model fitting. Four independent folds, two experiments holding out an entire source, and one refit for each of four configurations give 28 fits.

The [network](../../src/vf_multirate.py) takes prefiltered 200-sample detector windows on the 360 Hz grid. For development, create additional views at 250, 180 and 128 Hz with polyphase antialias filtering, then linearly interpolate to the original grid. Recompute the oriented waveform, residual from the unlabeled recording median and eight morphology descriptors in each view. Retain the original 14 RR features. Use a central 96-sample crop and a wider 192-sample crop pooled by two for four channels. Two convolutions with group normalization and a 24-dimensional embedding give 7,297 parameters per network. Fit descriptor scaling statistics on training examples only.

These are simulations on already filtered windows. Neither resampling nor augmentation changes detector locations or timing. The input signal for real replay has already passed through the original preprocessing at its native rate. Use the resulting window directly and recompute the new local features once. No reference annotations enter inference.

### Training and transfer

For eight epochs use 4,096 centers in batches of 128, the earlier patient and class weighting and hard V mining after epochs two and five. Pair each center with one randomly selected lower-resolution view, adding independent gain and noise to both. Use AdamW with learning rate 0.002, weight decay 0.01 and gradient norm clipping at one. Add to binary cross entropy 0.75 times mean squared score disagreement between views and 0.25 times a class-conditional penalty on differences between the two sources' embedding means and covariances. Skip a class if either source has fewer than two examples in a batch. For transfer from a single training source only consistency remains active.

The complete [seed 42](results/vfr-full.json) and [seed 73](results/vfr-replicate.json) fits are compared with [original-resolution training](results/vfr-single.json) retaining both penalties on two augmented original views and [multi-resolution training without either penalty](results/vfr-plain.json) at seed 42. The first control retains both temporal crops. The final refits verify checkpoint round trips against all selected original windows.

### Frozen decisions

The [selector](../../scripts/vfr_freeze.py) used development predictions only. It adds a weighted five-class log F/V ratio to each verifier logit and requires both seeds to support a change. Search 13 lower limits, eight upper limits and three weights, with endpoints zero and one disabling changes in that direction. In each of four development views reject increases in either error direction or decreases in V or F F1 relative to the mixture. Maximize the minimum reduction in pair errors, then total reductions, unchanged region width and parent weight. Prior expert scores remain fixed. The simulated 128 Hz view also activates the previous rate guard. The original mixture gate was fitted on these development patients, making selection scores optimistic.

Of 312 combinations, 112 qualified. The [frozen rule](results/vfr-frozen.json) converts an existing mixture F to V only when both combined F scores are at most 0.05, with parent weight 1. It cannot add any new F labels. Compare each individual checkpoint under the same limits, the mean of both raw primary scores, a tenfold stricter lower limit and a control omitting the parent odds. No cohort-specific selection. The [development report](results/vfr-development.json) gives 416 to 413 errors on original inputs and 440 to 431 on the simulated 128 Hz view. The single-resolution control produced 405 and 416 respectively.
