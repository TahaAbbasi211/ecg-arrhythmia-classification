# Pre-QRS morphology, CNN and RR for class S

## Question and design

Can a second classifier improve S without reducing N or V performance? Protect all existing V decisions in both directions. Require an increase in pooled S F1 with no loss of S recall or of N and V precision, recall and F1. Apply these checks separately to matched and [full counts](evaluation_protocol.md). The constraints concern point estimates. Individual patients may still decline and these checks do not prove population noninferiority.

* **Development.** The 22 MIT-BIH DS1 patients and all 32 [INCART](https://physionet.org/content/incartdb/1.0.0/) patients supply 97 recordings. INCART was an external test in the [earlier study](s_specialist.md). It is development data for this experiment. DS2 and SVDB do not enter this study.
* **Folds.** Keep the four DS1 patient folds. Independently split INCART by the patient numbers in the headers. Pair like-numbered folds. Every subject appears in validation exactly once per run. Use the existing 100-round HGB refitted on the other DS1 patients as the DS1 reference and the frozen 65-round production model as the INCART reference. Train the binary networks only on detector windows matched to N or S. No identifiers or annotation times enter inference.
* **Fresh test.** Reserve the entire [European ST-T Database](https://physionet.org/content/edb/1.0.0/) for testing. Its 90 two-hour records come from 79 subjects. The [linkage function](../../scripts/p_external.py) groups repeat recordings per the database documentation. Require the [270 file hashes](../../configs/edb.json), use MLII or II when available and otherwise channel zero. Resample from 250 to 360 Hz. The database was collected for ST-T research and contains different leads and case mix. Use the project's pre-existing symbol map, including the [SVPB symbol](https://www.physionet.org/physiobank/database/edb/annotations.shtml). Patient identifiers are local to each source. There is no global patient registry to verify identities across sites.
* **Freeze.** The detector and unlabeled feature extraction could run during model development. No EDB annotations were decoded for scoring before the decision rules and the [neural artifact](results/p-frozen.json) were frozen in `9d71c99`. Two HGB controls are reported as secondary analyses. Do not select or refit a winner on EDB.

## What the network sees

For each detected beat, [the extractor](../../src/p_region.py) uses 64 samples approximately 244 to 69 ms before the detector peak. Smooth over five samples, remove a linear trend and center. Normalize amplitude using the beat's QRS-region range, floored at 20% of the recording median range. Form median templates from beats with a previous-to-local RR ratio between 0.9 and 1.15 and QRS correlation above 0.9. Fall back to the full recording if fewer than five beats or less than 10% qualify.

The four channels contain the pre-QRS segment, its residual from the recording template, its residual from the median of two earlier and two later beats, and the QRS region. The [24 shape features](../../src/p_region.py) include amplitude, slope, energy, shifted correlation, local and template differences and QRS comparisons. These are proxies. A T wave, noise or a displaced peak can occupy the same interval. There are no independent P onset or offset labels in this study. Future intervals and templates make this an offline method.

The [CNN](../../src/p_hybrid.py) uses three strided convolutions, batch normalization, SiLU and temporal pooling. Its auxiliary branch takes 42 RR features or 42 RR plus 24 shape features. AdamW uses a learning rate of 0.003. Each of eight fixed epochs draws 16,384 samples with replacement in batches of 256. Sampling assigns 25% of total mass to S and 75% to N. Within each class a beat receives weight proportional to the inverse square root of that patient's class count. Apply random polarity, gain and additive noise in training. Scale auxiliary inputs with training-fold statistics only. Scores are uncalibrated.

## Does the P region help?

[Average precision](results/p-ablation.json) uses only matched N/S rows and the raw S ranking with seed 42. Each row pools validation predictions across the four patient folds. The QRS control masks the first three waveform channels during training and evaluation. The RR inputs, QRS channel, architecture and training budget stay fixed. Eight samples are shared between the QRS and pre-QRS windows. In the DS1-only control each model trains on the same DS1 training partition as the expanded version.

| Input or training control | DS1 | INCART |
|---|---:|---:|
| [QRS and RR](results/p-qrs_rr.json) | 0.354 | 0.628 |
| [All waveform channels without RR](results/p-cnn.json) | 0.185 | 0.156 |
| [All waveform channels and RR](results/p-cnn_rr.json) | 0.452 | 0.759 |
| [Same plus explicit shape descriptors](results/p-hybrid.json) | 0.447 | 0.546 |
| [Same full architecture trained on DS1 only](results/p-ds1_only.json) | 0.298 | 0.467 |
| HGB with timing | 0.602 | 0.745 |
| HGB with timing and shape descriptors | 0.537 | 0.807 |

The three pre-QRS channels improved pooled average precision for both development sources. They improved three of four DS1 folds and two of four INCART folds. The pooled score combines rankings across folds and can be affected by score scaling between fitted models. Adding the 24 explicit descriptors to the neural branch reduced average precision at this seed. Expanding the patient population helped the full architecture. The experiment does not isolate a physiologically verified P wave.

![Pre-QRS ablation on both development sources by patient fold](results/p-ablation.png)

## Decision and development results

Compare two full networks with seeds 42 and 73 averaged together, a timing-branch network with seed 42 and the equal mean of all three. Judge qualifying settings by the smaller gain in full S F1 across the two sources, breaking ties by mean gain. Search 1,075 operating points for each of four QRS correlation limits. Single-seed and classical controls are outside the primary model selection. [Search results](results/p-selection.json) include the best ineligible setting for models with zero qualifying settings.

The selected three-network average requires QRS correlation of at least 0.75. Use the baseline ratio `weighted S / (weighted N + weighted S)`. Promote N when this ratio is at least 0.001 and the neural score reaches 0.95. Demote S when the ratio is at most 0.98 and the neural score is below 0.60. All other predictions stay fixed. A V label can never be recovered as S. The operating points and model family were selected using the validation predictions, so development gains are optimistic.

| Matched development beats | S F1 before / after | N F1 before / after | V F1 both |
|---|---:|---:|---:|
| DS1 | 0.384 / 0.420 | 0.978 / 0.979 | 0.866 |
| INCART | 0.480 / 0.653 | 0.981 / 0.987 | 0.917 |
| [Pooled](results/p-oof.json) | 0.459 / 0.589 | 0.980 / 0.985 | 0.908 |

On 225,745 matched events, pooled S precision increased from 0.346 to 0.510 and recall from 0.682 to 0.696. There were 1,765 fewer N to S errors and 42 more true S calls. Full S F1 increased from 0.368 to 0.450. Matched S F1 declined for 10 of the 35 subjects with matched S references. Matched N F1 declined for nine of 54 subjects.

Refit on 198,718 N and 2,852 S examples from all 54 development subjects. The additional PyTorch archive occupies 101,627 bytes and requires the original HGB and Python runtime. Predictions from all three reloaded networks matched their original outputs on 2,520 development rows.

## Independent European ST-T results

**Keep the production HGB.** The [frozen ensemble](results/p-edb.json) increased pooled S and N F1 and preserved every V decision. Its full N precision fell by 0.104 percentage points. This alone failed the prespecified requirement. The interval for that difference includes zero, which does not establish safety or equivalence.

The first channel was used in all 90 recordings. No available channel was labeled II or MLII. Of 1,095 mapped S references (1,093 `S`, one `J` and one `a`), 1,080 matched classified peaks. The existing [symbol map](../../src/pipeline.py) excludes five lowercase `n` events. Lowercase `s` denotes ST changes. Eleven Q events participated in matching only. F remained an error. No patient or recording was removed. These results use the research detector on complete signals, without the app's input quality screen.

| Measure | Matched HGB | Matched CNN + RR | Full HGB | Full CNN + RR |
|---|---:|---:|---:|---:|
| Events | 785,194 | 785,194 | 863,513 | 863,513 |
| S precision | 0.05891 | 0.16132 | 0.02733 | 0.04206 |
| S recall | 0.43796 | 0.44259 | 0.43196 | 0.43653 |
| S F1 | 0.10385 | 0.23646 | 0.05142 | 0.07672 |
| N precision | 0.99933 | 0.99938 | 0.99282 | 0.99179 |
| N recall | 0.96172 | 0.96827 | 0.95563 | 0.96213 |
| N F1 | 0.98017 | 0.98358 | 0.97387 | 0.97673 |
| V precision | 0.14934 | 0.14934 | 0.04682 | 0.04682 |
| V recall | 0.97377 | 0.97377 | 0.89747 | 0.89747 |
| V F1 | 0.25897 | 0.25897 | 0.08900 | 0.08900 |

The improvement came mostly from 5,105 fewer N beats labeled S. Correct S calls rose from 473 to 478. The frozen V path still assigned 324 matched S beats to V. It also assigned 58,774 extra detections to V, which helps explain the low full V precision. The method cannot correct these decisions.

The detector produced 72,964 unmatched classifications. Within these, the N count rose from 4,915 to 5,787 while S fell from 9,275 to 8,403. Record e0305 alone accounted for 756 of the net 872 additional N calls. This shift outweighed the reduction in false N calls on matched beats. Retaining those detections changes the acceptance decision.

[Paired comparisons](results/p-paired.json) use 2,000 bootstrap samples of the 79 subjects, seed 42. The 95% intervals for changes in percentage points were +5.17 to +24.50 for matched S F1, +0.79 to +8.03 for full S F1, -4.23 to +6.49 for full S recall and -0.329 to +0.007 for full N precision. Among 58 subjects with S references, full S F1 rose in 26, held in 22 and fell in 10. Full N F1 fell in 13 of 79 subjects. The results support an improvement in pooled S F1. Evidence for better recall is inconclusive.

![Changes in full S F1 and N precision with patient bootstrap intervals](results/p-comparison.png)

## Secondary tree controls

Both secondary HGB models used the same 54 development patients, 100 boosting rounds, up to 12 leaves, balanced class weights and seed 42. The RR-only adjustment uses the 42 timing variables, with no QRS cutoff. The shape model adds the 24 explicit descriptors and requires QRS correlation of 0.75. Thresholds came from the same development search. The [audit](../../scripts/p_report.py) checked identical per-patient baseline matrices and constant V columns across all EDB comparisons.

| EDB model | Matched S F1 | Full S F1 | Full S recall | Full S precision | Full N F1 | Full N precision | All constraints |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline HGB | 0.10385 | 0.05142 | 0.43196 | 0.02733 | 0.97387 | 0.99282 | Reference |
| [CNN ensemble](results/p-edb.json) | 0.23646 | 0.07672 | 0.43653 | 0.04206 | 0.97673 | 0.99179 | Failed |
| [RR trees](results/p-edb-rr_tree.json) | 0.30952 | 0.07989 | 0.46484 | 0.04370 | 0.97790 | 0.99316 | Passed |
| [RR and shape trees](results/p-edb-p_tree.json) | 0.25666 | 0.07660 | 0.46210 | 0.04176 | 0.97735 | 0.99291 | Passed |

The RR control had the highest observed pooled S F1 and recovered 36 additional S calls on net. The patient bootstrap interval for the full S F1 gain was +0.94 to +9.69 percentage points. Its N precision interval for the change included zero. Full N F1 fell for 16 of 79 subjects, and full S F1 fell for 11 of the 58 with S references.

The RR and shape model recovered 33 additional S calls on net. Its full S F1 gain was +2.52 percentage points with a 95% interval of +0.78 to +7.83. Full N F1 fell for two subjects and full S F1 for six. The differing decision rules prevent attribution of those differences to the descriptors alone. Both tree models passed the pooled checks. Neither guarantees no harm per subject, and full S precision remained below 5% for every model. The intervals are descriptive without adjustment for multiple comparisons. Neither secondary comparison establishes a new production winner.

The independent comparison is now complete. Do not tune against these outcomes or use EDB as a fresh test in a subsequent experiment. A follow-up should address extra detections using development signals and validate the resulting detector and classifier together on untouched subjects. This is offline research without clinical validation.

## Reproduction

Use the repository root, Python 3.12 and the deep dependency group. Runs here used PyTorch 2.15.0 CPU and scikit-learn 1.9.1 for training. The locked test environment may differ. Use two OpenMP threads and one OpenBLAS thread to limit contention. Allow space for local training caches, 488 MB of EDB downloads and about 1.2 GB of temporary space during external evaluation. Recreate intermediates together after changing inputs or folds. The commands regenerate research results and local checkpoints.

```sh
uv sync --locked --group deep
uv run --locked --group deep python -m scripts.download_data --dataset mitdb
uv run --locked --group deep python -m scripts.download_data --dataset incartdb
uv run --locked --group deep python -m scripts.download_data --dataset edb
uv run --locked --group deep python -m scripts.s_data
uv run --locked --group deep python -m scripts.p_data
uv run --locked --group deep python -m scripts.p_train prepare hybrid cnn_rr cnn ds1_only qrs_rr
uv run --locked --group deep python -m scripts.p_classical
uv run --locked --group deep python -m scripts.p_ablation
uv run --locked --group deep python -m scripts.p_select
uv run --locked --group deep python -m scripts.p_freeze
uv run --locked --group deep python -m scripts.p_external
uv run --locked --group deep python -m scripts.p_controls
uv run --locked --group deep python -m scripts.p_report
uv run --locked --group deep python -m scripts.p_export_controls
```

The [control export script](../../scripts/p_export_controls.py) deterministically refits both trees using development data alone after the test. It stores two local JSON files under `runs/` and checks their scores against scikit-learn over all 237,235 development windows. The [export manifest](results/p-control-exports.json) records the digests and maximum absolute errors. External scores above came from the original scikit-learn runs.

For offline research with a local CSV, use a single mV lead and a new output file. This command checks the model hashes, runs both paths and stores the 360 Hz peak index and two labels per beat. No input data are uploaded.

```sh
uv run --locked --group deep python -m scripts.p_compare app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/p-comparison.csv
uv run --locked python -m scripts.p_compare app/samples/record_100.csv --column MLII_mV --fs 360 --model rr_tree --output runs/p-rr.csv
uv run --locked python -m scripts.p_compare app/samples/record_100.csv --column MLII_mV --fs 360 --model p_tree --output runs/p-shape.csv
```
