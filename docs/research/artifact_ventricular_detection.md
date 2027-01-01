# Artifact-aware ventricular detection

This offline experiment starts from the [CLD comparator](cycle_length_disentanglement.md) at `94cd48d`. It keeps all existing peak times and S and F calls. It can abstain on a suspected false V, upgrade an N, X or review call to V, or insert a new V. X means unclassified. Changing V to X leaves the detected peak in place and earns no credit for identifying its true class. Deployment assets are unchanged.

## Patients and study sequence

* The two classifiers use a historical development pool of 715 Icentia patients. The 60 previously held CLD patients became design and calibration data for this experiment. They define the 127 target misses.
* Commit `926f95e` fixed the first model and [48-patient reservation](../../configs/avd.json). Selection used aggregate annotation counts in segments 1–3 from 192 unused patients. The sample included 24 V-rich, 10 mixed, eight high-Q with V and six S controls without V.
* The [initial test](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/0fefdd8) gained three V but rejected one true V. Two gains and the loss were in p00962, so patient totals alone hid the error. A [preservation rule](../../scripts/avd_review.py) now keeps a broad, early V with a longer following interval, near-two-cycle timing and a preferential ventricular shape match. The revised 48-patient result is exploratory.
* Commit `dad5b76` fixed the revision and the [second reservation](../../configs/avd-confirmation.json) before scoring 32 other patients. Selection considered segments 1–6 of the remaining 144 patients and prioritized 16 by V count, eight by Q and eight by S, all with V. Each patient contributes one segment. Both new samples are enriched by reference counts. Only the second is independent for the revised rule.

## Verification and expansion

[Feature extraction](../../src/avd_features.py) measures slope, concentration of energy, noise around the beat, relative gain, width, local RR variation and similarity to predicted N and V shapes. The gap search scales slope energy against nearby peaks and requires over 300 ms clearance. Template retrieval excludes nearby beats and uses future as well as past observations. This requires an offline recording.

[Training](../../scripts/avd_train.py) caps examples by patient and stratum, downweights large strata and balances the binary classes. Separate boosted [trees](results/avd-trees.json) estimate retention on 50,673 examples and recovery on 185,709. The numeric export is checked against the fitted estimators. Inference uses only the signal and prior predictions.

[Nine decision routes](../../src/avd_guard.py) combine the logits with local evidence. [Calibration](../../scripts/avd_calibrate.py) sets each cutoff to the larger of a design floor and the worst eligible control score rounded up to 0.01 plus 0.15. A V match at either tolerance protects against suppression in calibration. An upgrade requires V at both tolerances to escape the negative controls. The [frozen counts](results/avd-frozen.json) were unchanged when omitting the target group or leaving out each patient's contribution to the cutoffs. This checks threshold sensitivity only. The broad and review routes had no eligible negative controls, and several others had very few. Scores are not probabilities.

## Outcomes

One-to-one matching is repeated at ±100 and ±150 ms on the 360 Hz timeline. Misses remain in the recall denominator. Unmatched predictions count inside annotated coverage. Q matches and predictions outside coverage are excluded. The final timeline is rematched to check the event accounting.

| Patients at ±100 ms | V correct / references, CLD → revised | V false positives | V precision | V recall | Recovered / lost |
|---|---|---|---|---|---|
| 60 design | 1,997 → 2,007 / 2,139 | 6,624 → 2,746 | 23.164 → 42.226% | 93.361 → 93.829% | 10 / 0 |
| 48 exploratory | 1,165 → 1,168 / 1,320 | 1,019 → 978 | 53.342 → 54.427% | 88.258 → 88.485% | 3 / 0 |
| 32 independent | 254 → 257 / 312 | 491 → 488 | 34.094 → 34.497% | 81.410 → 82.372% | 3 / 0 |

| Patients at ±150 ms | V correct, CLD → revised | V false positives | V precision | V recall |
|---|---|---|---|---|
| 60 design | 1,998 → 2,008 | 6,516 → 2,656 | 23.467 → 43.053% | 93.408 → 93.876% |
| 48 exploratory | 1,167 → 1,170 | 959 → 921 | 54.892 → 55.954% | 88.409 → 88.636% |
| 32 independent | 254 → 257 | 462 → 459 | 35.475 → 35.894% | 81.410 → 82.372% |

At ±100 ms the initial rule yielded 2,007 correct and 1,899 false V on the design group and 1,167 correct and 978 false V on the first independent test. Protection retained 847 more false alarms in the design group and preserved the one lost V in the first test. On the second sample both versions gave identical results. No preservation veto was triggered there, so whether this safeguard generalizes remains open.

### Where the changes came from

The 127 design misses exclude 15 V called S that remain unchanged. The screened stage only suppresses V. Verification recovers six existing peaks and expansion inserts four peaks, across six patients overall.

| Previous call at ±100 ms | Misses | Recovered | Remaining |
|---|---:|---:|---:|
| N | 56 | 3 | 53 |
| X | 34 | 1 | 33 |
| Review | 8 | 2 | 6 |
| Missing peak | 29 | 4 | 25 |
| Total | 127 | 10 | 117 |

The gap search proposed 16 of 29 missing peaks and accepted three in p02294 and one in p09191. Reclassification recovered V in p05523, p06921, p07553 and p10914. Of 3,878 fewer false V across 16 patients, 3,836 were extra peaks and 42 matched N. Another 85 suppressions were unscored. Three patients accounted for 3,830 of the reduction (p03612, p10396 and p06577).

The first test recovered two missing peaks in p00962 and one in p03162. Twelve patients had fewer false V. On confirmation, all three recovered peaks came from p04558. Excluding that patient leaves no recall gain. Three other patients each had one fewer false V, two unmatched and one on N. Ten further suppressions matched Q and are unscored. All gains on the two new samples came from gap expansion. Neither sample showed recovery through reclassification.

N and S precision and recall were unchanged on the two new samples at both tolerances. There were no reference F beats to evaluate. The small, concentrated gains and selected records do not establish non-inferiority or effectiveness on an unselected population. Training results are in-sample.

## Audit files and reproduction

The [main report](results/avd-results.json) includes the CLD baseline, original rule, protected suppression, verification and full expansion. See [events](results/avd-changes.csv), [misses](results/avd-misses.csv) and [patient counts](results/avd-patients.csv). The [confirmation report](results/avd-confirmation-results.json) has separate [events](results/avd-confirmation-changes.csv), [misses](results/avd-confirmation-misses.csv) and [patient counts](results/avd-confirmation-patients.csv). In the event files, protected rows are vetoed decisions. The [signal replay](results/avd-replay.json) checks changed positions from the raw lead for every recovery patient, the largest design suppression and all changed confirmation patients.

Rebuild both CLD evaluation caches first, then use the same local dataset access and a single thread per numerical library. The reservation scripts verify existing manifests. Training creates local scores for development and design only. Both held samples use the exported trees directly.

```sh
uv run --locked python -m scripts.avd_cache
uv run --locked python -m scripts.avd_reserve
uv run --locked python -m scripts.avd_train
uv run --locked python -m scripts.avd_calibrate
uv run --locked --group deep python -m scripts.avd_cache --held
uv run --locked python -m scripts.avd_report
uv run --locked python -m scripts.avd_confirm_data
uv run --locked --group deep python -m scripts.avd_confirmation
uv run --locked --group deep python -m scripts.avd_replay
uv run --locked python -m pytest -q tests/test_avd.py
```

For offline inspection of one single-lead CSV, provide its actual sampling frequency and a new output file. Positions in the output use 360 Hz.

```sh
uv run --locked --group deep python -m scripts.avd_review lead.csv --lead ECG --fs 250 --patient icentia-p02294 --output evidence.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/), [DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952). Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
