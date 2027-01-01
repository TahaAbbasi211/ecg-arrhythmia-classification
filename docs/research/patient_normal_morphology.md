# Patient-adaptive normal morphology and V suppression

This research-only step verifies V predictions from [LQR](low_amplitude_qrs_recovery.md) at `d68ff47`. It keeps all peak times, every earlier S and F call and every V added by LQR. A candidate may remain V, become unclassified (X), or receive N. X is an abstention and earns no credit for identifying a reference N. Production and mobile assets are unchanged.

## Study sequence

* **Training and design.** Three boosted tree classifiers use 715 historical patients. The 210 other prior patients and the target p03890 also informed threshold and route design. The target had already been studied. It is not independent evidence.
* **First test.** Commit `11d1bc4` fixed the classifiers, rejection and restoration thresholds, timing safeguards and [40 patients](../../configs/pnm.json) before scoring. The reservation used the remaining 40 patients from the earlier pool, ranking their segments 1–24 by V count and then Q count.
* **Safety revision.** The [first result](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/b8a71fd) exposed an error in p04435. A reference S previously called V became N. S recall stayed the same, but the new N false positive lowered N precision. Two other initial N changes matched Q. The revised rule keeps the original V suppression decisions and allows N only for repeated wide morphology. On these 40 patients V suppression was prespecified. The revised N decision is exploratory.
* **Confirmation.** Commit `5157d91` fixed this restriction and [another 24 patients](../../configs/pnm-confirmation.json). From 96 further unused patients, the [selection script](../../scripts/pnm_confirm_data.py) considered segments 1–6, selecting 16 patients by V burden and eight more by S burden with V present. Each patient contributes one segment. These samples are enriched by reference counts. Precision depends on the prevalence and difficulty of each sample.

## Method

The [normal-template model](../../src/pnm_features.py) derives centered waveform and derivative features from one physical lead. It compares each V to predicted N and V examples sampled throughout the same recording, excluding beats within two seconds. It computes timing on both the full timeline and a high-slope sequence. The second estimate is useful where short secondary detections distort local RR. The method uses future context and is intended for offline evaluation.

[Training](../../scripts/pnm_train.py) uses consistent labels at both tolerances. It balances each binary task and downweights larger patient strata. The [three numeric tree ensembles](results/pnm-trees.json) score V, N and extra detections inside annotated coverage. The artifact classifier uses unmatched detections as a proxy. No independent artifact annotation is available.

The [verification rules](../../src/pnm.py) protect early beats with substantial slope, then combine morphology, timing, neighboring amplitudes, noise and the three scores. A repeated wide pattern needs at least 50 qualifying calls and at least 15% of the evaluated V candidates in that recording. The same rule is applied to every patient. No record ID participates in inference.

[Calibration](../../scripts/pnm_calibrate.py) takes the worst unsafe score across the final model and five patient-disjoint training folds. Suppression is unsafe when V matches at either tolerance. N restoration is unsafe for any scored non-N match at either tolerance. For each route, the limit is at least the prespecified floor and otherwise 0.15 above the worst control rounded up to 0.01. Q and uncovered predictions are unscored. The [limits](results/pnm-frozen.json) are empirical. The repeated route had just one patient with a V control and the duplicate route had none. Zero observed loss cannot establish that V recall is protected in other populations.

## Results

[Evaluation](../../scripts/pnm_report.py) uses one-to-one matching on a 360 Hz timeline at ±100 and ±150 ms. It compares the previous grid, suppression to X only, initial N restoration and the restricted default. The timeline is rematched for every record with a change. Missed beats remain in the recall denominator.

### p03890

At ±100 ms, false V fell from **1,519 to 138** (90.92% reduction). Precision rose from 0.197% to 2.128%. Only three of five reference V were detected in both arms. V recall stayed at 60%. N precision rose from 99.870% to 99.904% and N recall from 64.502% to 87.306%. The target still has very low V precision.

| Reference at ±100 ms | V changed to N | V changed to X |
|---|---:|---:|
| N | 1,085 | 289 |
| Extra detection | 0 | 7 |
| Q, excluded from metrics | 69 | 133 |

Of 1,583 changes, 202 were unscored. Among scored changes, 1,085 restored N and 296 were abstentions. The repetitive route contributed 1,380 fewer false V. One was removed by the noise rule. Of the 138 remaining false V, 130 matched N and eight were extra detections. At ±150 ms false V fell from 1,518 to 137 without a V loss.

### Independent patients

| Group at ±100 ms | V false positives | V precision | V correct / reference | V recall | Patients with fewer false V |
|---|---|---|---|---|---|
| First test | 255 → 242 | 33.420 → 34.595% | 128 / 141 | 90.780% | 11 / 40 |
| Confirmation | 399 → 389 | 71.171 → 71.689% | 985 / 1,071 | 91.970% | 6 / 24 |
| Both groups | 654 → 631 | 62.988 → 63.819% | 1,113 / 1,212 | 91.832% | 17 / 64 |

In the first sample, the 13 scored changes were 11 extra detections, one N and one S. In confirmation, the ten were nine extra detections and one N. All 23 became X. Another 23 unscored calls (22 Q, one outside coverage) also became X. No automatic N restoration occurred in either sample under the restricted rule. These results validate the observed suppression effect only. The large improvement in N recall for p03890 has no independent replication.

There was no observed loss of a correct V, and no new N false positive in the revised evaluation. N and S precision and recall were unchanged on both samples. No F reference beats were available. Of the 50 patients with a false V, 17 benefited. Excluding the largest contributor leaves 20 fewer false V. The middle 95% of 20,000 paired patient bootstrap resamples of the pooled cohort gave a V precision gain of 0.368 to 1.588 percentage points. The pooled result describes the unchanged V suppression rule. Only the second group was untouched by the revision to N restoration.

At ±150 ms the first sample went from 239 to 227 false V, and confirmation from 386 to 379. Pooled precision rose from 64.039% to 64.747%. V recall was again 1,113/1,212. The smaller number of suppressed false calls reflects the different match tolerance.

## Audit files and reproduction

The [main report](results/pnm-results.json), [patient metrics](results/pnm-patients.csv) and [changed calls](results/pnm-changes.csv) cover the target, historical data and first test. The [first replay](results/pnm-replay.json) recomputes labels from signal for the target, all three first-test patients with initial N changes and two further independent records. The [confirmation report](results/pnm-confirmation-results.json), [patient metrics](results/pnm-confirmation-patients.csv), [changed calls](results/pnm-confirmation-changes.csv) and [signal replay](results/pnm-confirmation-replay.json) cover the follow-up. The [sensitivity report](results/pnm-sensitivity.json) resamples whole patients with replacement, preserving each pair of before and after counts.

Rebuild the [LQR](low_amplitude_qrs_recovery.md) caches including replication. The steps below use one numerical thread per process and the existing Icentia file cache. The reservation scripts verify the committed manifests. The model was fixed before each test. The current report reproduces both the initial and revised decisions.

```sh
uv run --locked python -m scripts.pnm_reserve
uv run --locked python -m scripts.pnm_cache
uv run --locked python -m scripts.pnm_train
uv run --locked python -m scripts.pnm_calibrate
uv run --locked --group deep python -m scripts.pnm_prepare
uv run --locked python -m scripts.pnm_confirm_data
uv run --locked python -m scripts.pnm_report
uv run --locked --group deep python -m scripts.pnm_replay
uv run --locked --group deep python -m scripts.pnm_prepare --confirmation
uv run --locked python -m scripts.pnm_report --confirmation
uv run --locked --group deep python -m scripts.pnm_replay --confirmation
uv run --locked python -m scripts.pnm_sensitivity
uv run --locked python -m pytest -q tests/test_pnm.py
```

For offline inspection of one ECG lead, use the actual patient identifier and sampling frequency. The [review command](../../scripts/pnm_review.py) writes a new CSV with prior and final labels, the protection flag, route, logits and margins. Positions use 360 Hz.

```sh
uv run --locked --group deep python -m scripts.pnm_review lead.csv --lead ECG --fs 250 --patient icentia-p03890 --output pnm.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/), [DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952). Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
