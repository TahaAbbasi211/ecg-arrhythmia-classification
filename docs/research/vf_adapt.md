# Test-time adaptation with V/F prototypes

## Frozen protocol

Compare with the [multi-resolution verifier](vf_multirate.md). The target is fewer combined V/F errors on strict DS2 with unchanged N and S classifications and preservation of the 128 Hz results on SVDB and Long-term ECG. All five cohorts have been inspected in earlier studies. They are outside training and threshold fitting but cannot provide a fresh confirmatory test.

Learn a diagonal distance metric and two class centers using matched V/F centers in four patient-disjoint development folds. The full refit uses 23,548 V and 627 F beats from 47 of 54 patients. Each patient contributes equal weight within a class. Scale channels by pooled within-class variation and emphasize separation of the two training centers. Inputs include 24 pooled residual QRS values, four existing timing features, amplitude relative to the block median, residual energy and two slopes. See the [fit and folds](results/vfa-training.json).

At inference all network weights stay fixed. For each offline block, rebuild two local prototypes per query from five nearest pseudo-labeled examples per class. Require six candidates for each class. Exclude the query even with distance ties. The Transformer and multi-resolution decisions must agree on each example. V examples also require the original verifier to favor V over F and the mean neural F score to be below 0.05. Use only inputs from this block, including later beats. No state persists across blocks. This is transductive and unsuitable for causal monitoring.

Only previous V calls can change to F in the primary rule. The normalized distance margin is (distance to V minus distance to F) divided by their sum. For an original conditional F score in [0.10, 0.50), require a neural score of at least 0.40 and a local margin above 0.30. A prior F supported by the Transformer, mixture and conditional score of at least 0.50 can be restored if the margin is positive. Keep prior decisions when support is insufficient or source sampling is below 180 Hz. The latter protects the lower-rate cohorts where native training examples are absent.

[Development](results/vfa-development.json) used 80 combinations of conditional, neural and margin thresholds. Require nonincreasing pair errors and nondecreasing V and F F1 both pooled and without patient 208. Maximize error reduction without 208 first, then pooled, then favor fewer changes and higher thresholds. The inherited mixture gate and thresholds used these development patients, so these results include selection bias. Eight recordings qualified. Errors fell from 413 to 403 overall and from 216 to 212 without 208.

[Locked controls](results/vfa-frozen.json) replace the metric with unscaled inputs, replace local prototypes with global centers, omit distance checks, disable restoration, lift the sampling restriction or allow bidirectional corrections. The last control demotes F when the neural score is below 0.20 and local margin below 0.30. It performed better in development but risks additional lost F calls, the regression targeted on strict DS2. Keep the one-way rule primary. No control replaces the primary after replay.


## Exploratory disagreement analysis

After the primary replay showed one more error on strict DS2, test a separate rule based on the earlier rate-only comparison. Below 180 Hz retain the multi-resolution decisions. At higher rates default to the Transformer. When the two models disagree, keep the multi-resolution label if local prototypes support it by a margin greater than 0.30. Compare against both the multi-resolution baseline and the same rate routing without adaptation. This follow-up reuses the frozen metric, support sets and margin without a new threshold search. It is exploratory because the cohorts informed the design.
