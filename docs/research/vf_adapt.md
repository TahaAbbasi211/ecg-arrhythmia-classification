# Test-time adaptation with V/F prototypes

**Keep the prototype models in research.** The frozen rule recovered five F calls but lost six V calls on strict MIT-BIH DS2. In an exploratory follow-up, the Transformer at higher rates with the multi-resolution model at lower rates gave the fewest DS2 errors. Adding local arbitration helped European ST-T and cost one additional DS2 error. All comparisons preserve every predicted N and S label. The deployed model remains unchanged.

![Paired differences in V and F errors on the two higher-rate cohorts](results/vfa-comparison.png)

## Paired results

Commit `156930d` fixed recovery before replay. Commit `d7499c3` recorded the exploratory analysis after the first DS2 results. The [audited summary](results/vfa-summary.json) compares combined V as F and F as V counts on identical detections. Support counts indicate blocks with sufficient pseudo-labels before the sampling guard. The two rightmost columns are exploratory.

| Cohort | Supported blocks | Multi-resolution | Frozen recovery | Rate routing | Routing with prototypes |
|---|---:|---:|---:|---:|---:|
| [Strict DS2](results/vfa-mitdb.json) | 4 / 21 | 72 | 73 | 66 | 67 |
| [European ST-T](results/vfa-edb.json) | 13 / 90 | 169 | 159 | 156 | 153 |
| [SVDB](results/vfa-svdb.json) | 5 / 78 | 25 | 25 | 25 | 25 |
| [Long-term ECG](results/vfa-ltdb.json) | 70 / 151 | 1,551 | 1,551 | 1,551 | 1,551 |
| [Long Term AF](results/vfa-ltafdb.json) | 8 / 72 | 45 | 45 | 45 | 45 |

The 95% intervals below use 2,000 paired bootstrap draws over patients on strict DS2 and European ST-T. Other cohorts use records because patient identities cannot be verified. Intervals describe changes in error counts conditional on fixed predictions. They omit selection uncertainty. Precision, recall and F1 use the [full event protocol](evaluation_protocol.md). N and S metrics also matched within every unit on matched events alone. Reference N or S beats already predicted as V or F can still switch between those two errors.

### MIT-BIH

Strict DS2 includes 21 held-out patients and excludes record 202 because record 201 is in development. Frozen recovery increased V as F from 35 to 41 and reduced F as V from 37 to 32. The net change was +1 [0, +3]. V F1 fell from 95.69% to 95.67%. F precision fell from 61.82% to 61.04%, recall rose from 35.14% to 36.43%, and F1 rose from 44.81% to 45.63%. Unscaled features also gave 73 errors. Global centers left 72 and removing distance checks gave 75.

[Rate routing](results/vfa-routing-mitdb.json) reduced errors by six [−20, +2], with V F1 of 95.81% and F F1 of 46.00%. Arbitration reduced errors by five [−16.03, +2] versus the multi-resolution model and added one [0, +3] versus routing alone. V F1 reached 95.79% and F F1 reached 45.93%. With arbitration, patient 213 improved by five, 210 improved by one and 200 worsened by one. Removing 213 leaves no net improvement for either exploratory method.

### European ST-T and lower rates

Frozen recovery corrected ten F calls on two patients, for a change of −10 [−28, 0]. It also reassigned 17 N beats already mislabeled V to F. [Exploratory arbitration](results/vfa-routing-edb.json) reduced errors by 16 [−61, +9] versus the multi-resolution model and by three [−8, 0] versus routing alone. V F1 increased from 69.27% to 69.96% and F F1 from 10.17% to 12.44%. Patient e0605 accounted for 20 fewer errors. Excluding that patient leaves four additional errors.

All three guarded methods retained every prior prediction on [SVDB](results/vfa-routing-svdb.json), [Long-term ECG](results/vfa-routing-ltdb.json) and [Long Term AF](results/vfa-routing-ltafdb.json). SVDB F recall remains 2 of 23. Removing the guard on long-term ECG recovered 76 F beats and lost 1,170 V beats, raising the total to 2,645. On SVDB it reassigned one S already called V to F. The AF control has no F references and removing the guard added seven false F calls across all classes.

A useful next test would lock the simple rate routing as comparator and evaluate prototype reliability on previously unused patients with independently verified F labels. Training needs more patients with F at native low rates. These observations do not establish clinical benefit or generalization to new patients.

## Frozen protocol

Compare with the [multi-resolution verifier](vf_multirate.md). The target is fewer combined V/F errors on strict DS2 with unchanged N and S classifications and preservation of the 128 Hz results on SVDB and Long-term ECG. All five cohorts have been inspected in earlier studies. They are outside training and threshold fitting but cannot provide a fresh confirmatory test.

Learn a diagonal distance metric and two class centers using matched V/F centers in four patient-disjoint development folds. The full refit uses 23,548 V and 627 F beats from 47 of 54 patients. Each patient contributes equal weight within a class. Scale channels by pooled within-class variation and emphasize separation of the two training centers. Inputs include 24 pooled residual QRS values, four existing timing features, amplitude relative to the block median, residual energy and two slopes. See the [fit and folds](results/vfa-training.json).

At inference all network weights stay fixed. For each offline block, rebuild two local prototypes per query from five nearest pseudo-labeled examples per class. Require six candidates for each class. Exclude the query even with distance ties. The Transformer and multi-resolution decisions must agree on each example. V examples also require the original verifier to favor V over F and the mean neural F score to be below 0.05. Use only inputs from this block, including later beats. No state persists across blocks. This is transductive and unsuitable for causal monitoring.

Only previous V calls can change to F in the primary rule. The normalized distance margin is (distance to V minus distance to F) divided by their sum. For an original conditional F score in [0.10, 0.50), require a neural score of at least 0.40 and a local margin above 0.30. A prior F supported by the Transformer, mixture and conditional score of at least 0.50 can be restored if the margin is positive. Keep prior decisions when support is insufficient or source sampling is below 180 Hz. The latter protects the lower-rate cohorts where native training examples are absent.

[Development](results/vfa-development.json) retained 76 of 80 combinations of conditional, neural and margin thresholds. Require nonincreasing pair errors and nondecreasing V and F F1 both pooled and without patient 208. Maximize error reduction without 208 first, then pooled, then favor fewer changes and higher thresholds. The inherited mixture gate and thresholds used these development patients, so these results include selection bias. Eight recordings qualified. Errors fell from 413 to 403 overall and from 216 to 212 without 208.

[Locked controls](results/vfa-frozen.json) replace the metric with unscaled inputs, replace local prototypes with global centers, omit distance checks, disable restoration, lift the sampling restriction or allow bidirectional corrections. The last control demotes F when the neural score is below 0.20 and local margin below 0.30. It performed better in development but risks additional lost F calls, the regression targeted on strict DS2. Keep the one-way rule primary. No control replaces the primary after replay.


## Exploratory disagreement analysis

After the primary replay showed one more error on strict DS2, test a separate rule based on the earlier rate-only comparison. Below 180 Hz retain the multi-resolution decisions. At higher rates default to the Transformer. When the two models disagree, keep the multi-resolution label if local prototypes support it by a margin greater than 0.30. Compare against both the multi-resolution baseline and the same rate routing without adaptation. This follow-up reuses the frozen metric, support sets and margin without a new threshold search. It is exploratory because the cohorts informed the design.

## Reproduction

Use Python 3.12 and the [multi-resolution training files, checkpoints and replay inputs](vf_multirate.md#reproduction). Run in a separate checkout to keep the archived results intact. The report alone reads the committed files without PyTorch or waveform data.

```sh
uv run --locked python -m scripts.vfa_train
uv run --locked python -m scripts.vfa_freeze
uv run --locked --group deep python -m scripts.vfa_cache mitdb svdb ltdb edb ltafdb
uv run --locked --group deep python -m scripts.vfa_evaluate mitdb svdb ltdb edb ltafdb
uv run --locked --group deep python -m scripts.vfa_evaluate --exploratory mitdb edb svdb ltdb ltafdb
uv run --locked python -m scripts.vfa_report
uv run --locked python -m pytest -q tests/test_vfa.py
uv run --locked --group deep python -m scripts.vft_review app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/vfa-review.csv --adapt
```

[Replay](../../scripts/vfa_evaluate.py) verifies the archived decisions, input hashes, model hashes and strict DS2 split. It reads the reference labels after each block has been scored. The [report](../../scripts/vfa_report.py) reconstructs confusion matrices by unit. The [CSV tool](../../scripts/vft_review.py) appends frozen recovery, local margin, rate routing and arbitration. A missing margin indicates an ineligible event or insufficient support. A margin can appear at 128 Hz even when the sampling guard prevents changes. Supply an unused output path. The sample retained all earlier 17 columns on 73 events. Portable and cached paths agreed on labels for 4,930 events and on local margins within 0.00001 for 402 eligible calls across MIT-BIH 213 and SVDB 873.
