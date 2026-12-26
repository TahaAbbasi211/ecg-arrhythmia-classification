# Recovering missed F beats from N predictions

**Keep this in research.** The frozen multi-task rule recovered nine F beats but lost one correct N on European ST-T. It failed the preservation criterion. A subsequent exploratory combination recovered 21 F beats with no N, S or V regression across the five cohorts. All gains came from two patients. The recordings were held out of training and used in earlier experiments. The combination needs testing on previously unused patients.

![F recoveries and correct N labels lost by method](results/frec-comparison.png)

## Full-event results

Commit `7eab0e6` fixed the primary method and controls before replay. Commit `b02ffaf` recorded the exploratory combination after initial results were known. The [audited comparisons](results/frec-summary.json) use the same event matching, missed references, extra detections, X calls and referrals as [the previous study](vf_ssl.md). The last two columns describe the exploratory combination.

| Cohort | Previous F recall | Frozen F recall | Combined F recall | F recovered / correct N lost |
|---|---:|---:|---:|---:|
| [Strict DS2](results/frec-mitdb.json) | 141/387 (36.43%) | 36.43% | [160/387 (41.34%)](results/frec-combo-mitdb.json) | 19 / 0 |
| [European ST-T](results/frec-edb.json) | 67/354 (18.93%) | 21.47% | [69/354 (19.49%)](results/frec-combo-edb.json) | 2 / 0 |
| [SVDB](results/frec-svdb.json) | 2/23 (8.70%) | 8.70% | [8.70%](results/frec-combo-svdb.json) | 0 / 0 |
| [Long-term ECG](results/frec-ltdb.json) | 1,156/2,908 (39.75%) | 39.75% | [39.75%](results/frec-combo-ltdb.json) | 0 / 0 |
| [Long Term AF](results/frec-ltafdb.json) | No F references | — | [Unchanged](results/frec-combo-ltafdb.json) | 0 / 0 |

The paired 95% intervals below use 2,000 bootstrap draws over patients on strict DS2 and European ST-T. Other cohorts use records because patient linkage is unverified. Intervals describe fixed predictions and exclude model-selection uncertainty. The exploratory method preserved S and V decisions and N recall within every unit. N precision and F1 held or improved on both full and matched events.

* **Strict DS2.** Among 21 held-out patients, only 213 changed. The single-task model supplied all 19 recoveries in the combination. F recall increased by 4.91 percentage points [0.00, 5.22] with 1,998 valid draws. Precision rose from 62.95% to 65.84% and F1 from 46.15% to 50.79%. N F1 rose from 97.32% to 97.34%. Requiring agreement with the loose multi-task control recovered five F beats.
* **European ST-T.** The frozen rule changed one correct N on e0207, reducing N recall from 98.684863% to 98.684735%. It recovered nine F and reassigned one V already mistaken for N on e0605. The exploratory rule only changed two F beats on e0605 among 79 patients. F recall increased by 0.56 percentage points [0.00, 0.84]. F precision rose from 9.93% to 10.19% and F1 from 13.02% to 13.39%. Both improvements disappeared when the benefiting patient was excluded from each cohort.
* **128 Hz cohorts.** All decisions stayed fixed by design. Lifting the guard for the frozen rule recovered 298 F beats on long-term ECG, reaching 50.00% recall. This lost 22 correct N calls and assigned F to 189 V beats already called N. On the AF control one V already called N became a false F. SVDB had no changes.

### Model comparisons

Each replay cell gives F recovered / correct N lost. Average precision (AP) uses the binary head among previously predicted N beats on development folds. It measures ranking before local confirmation. The single-task control uses the binary head alone for decisions. Other individual runs require both classifier heads. These comparisons do not isolate an independent recall benefit from every component.

| Run | Development AP | Strict DS2 | European ST-T |
|---|---:|---:|---:|
| [Multi-task, seed 42](results/frec-full.json) | 0.116 | 0 / 0 | 17 / 12 |
| [Multi-task, seed 73](results/frec-replicate.json) | 0.077 | 1 / 0 | 12 / 12 |
| [Uniform pooling](results/frec-uniform.json) | 0.094 | 0 / 0 | 19 / 48 |
| [Single task](results/frec-single.json) | 0.065 | 19 / 0 | 21 / 9 |
| [Unit loss weights](results/frec-unit.json) | 0.087 | 0 / 0 | 14 / 62 |
| Frozen two-seed rule | — | 0 / 0 | 9 / 1 |
| Without neighbors | — | 9 / 6 | 29 / 671 |
| Strict two-seed rule | — | 0 / 0 | 2 / 0 |

The [exploratory development comparison](results/frec-combo-development.json) recovered five F beats with zero N loss, including three recoveries outside 208. The unguarded union of single-task and multi-task predictions lost nine correct N beats on European ST-T. The next comparison should lock the combination and the strict control before obtaining new patient data. Include people with isolated F beats, since the current local confirmation requires prior F calls.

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

## Reproduction

Use Python 3.12 and the [selective review checkpoints, data and caches](vf_ssl.md#reproduction). Training used CPU PyTorch 2.15.0. Use a separate checkout when preserving archived results. The [report](../../scripts/frec_report.py) alone uses committed results without ECG data or PyTorch.

```sh
uv run --locked --group deep python -m scripts.frec_train full replicate uniform single unit
uv run --locked python -m scripts.frec_freeze
uv run --locked --group deep python -m scripts.frec_evaluate mitdb edb svdb ltdb ltafdb
uv run --locked --group deep python -m scripts.frec_evaluate --exploratory mitdb edb svdb ltdb ltafdb
uv run --locked python -m scripts.frec_report
uv run --locked --group deep python -m pytest -q tests/test_frec.py
uv run --locked --group deep python -m scripts.vft_review app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/frec-review.csv --recover-f
```

[Replay](../../scripts/frec_evaluate.py) verifies local model and block hashes, prior decision matrices, referral counts and strict DS2 membership. The previous five-class and rate-routed predictions are cached before this experiment. Reference labels are read after each block is scored. This workflow uses whole-block templates, including later beats, so it is offline only.

The [CSV tool](../../scripts/vft_review.py) appends the primary, strict, single-task, exploratory combination and corroborated labels plus the uncalibrated consensus score for previous N calls. Use an unused output path. The sample preserved the 26 earlier columns on 73 events. Portable and cached paths gave identical decisions on 4,930 detections across MIT-BIH 213 and SVDB 873. Scores matched within 0.000001 on all 4,480 prior N predictions.
