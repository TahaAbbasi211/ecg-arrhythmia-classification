# Cross-patient normal template retrieval and selective beat verification

Research only. This offline stage follows [patient-adaptive normal morphology](patient_normal_morphology.md). It reduced false V calls on 14 of 40 independent Icentia patients at ±100 ms. Six patients gained correct N labels from previously unclassified detections (X). No independent X became S. Deployment assets are unchanged.

## Paired results

The comparator is the restricted PNM restoration rule. Both arms use the same timeline and one-to-one matching. Q and unmatched events outside annotated coverage are excluded from scored metrics. Unmatched peaks inside coverage count as false positives when given a class.

| Sample | Tolerance | V false positives before → after | V precision before → after | V detected / reference, both | Additional correct N | Correct X → N |
|---|---|---|---|---|---|---|
| p03890, development | ±100 ms | 138 → 18 | 2.13% → 14.29% | 3 / 5 | 136 | 109 |
| p03890, development | ±150 ms | 137 → 18 | 2.14% → 14.29% | 3 / 5 | 136 | 109 |
| 40 independent patients | ±100 ms | 568 → 500 | 27.46% → 30.07% | 215 / 245 | 68 | 14 |
| 40 independent patients | ±150 ms | 529 → 465 | 28.90% → 31.62% | 215 / 245 | 68 | 14 |

At ±100 ms on **p03890**, 27 false V became correct N. Another 93 became X, comprising 87 N and six extra peaks. Of 428 N initially labeled X, 109 were restored, including 91 previously suppressed V. The net number of N labeled X fell to 406. The remaining 18 false V comprise 16 N and two extra peaks. Two true V remain undetected as V. There were 69 additional unscored changes.

In the **independent sample** at ±100 ms, 54 false V became correct N and 14 extra peaks became X. Another 14 of 248 N labeled X became N, split evenly between previous V suppressions and other X. The extra peaks moved to X offset the 14 restored X in the total scored X count. N recall rose from 98.505% to 98.552% with no new scored N false positives. Eight patients gained N. The 49 unscored changes include eight assignments to N with unknown correctness.

S remained at 240/327 detected and 240/646 precision. Only one S was labeled X at ±100 ms and four at ±150 ms. None was recovered. The sole correct X → S in training provides insufficient evidence for independent S recovery. No F references were available. Thirty V remained missed as V. No patient lost a previously correct V at either tolerance. The sample cannot establish a prospective safety guarantee.

The greatest reduction came from p06781 (39 of 68). Removing this patient leaves 29 fewer false V. A [paired bootstrap](results/npr-sensitivity.json) resampled whole patients 20,000 times. The 2.5th and 97.5th percentiles of pooled V precision gain were +0.74 and +5.37 percentage points at ±100 ms. These estimates describe a selected cohort.

## Design and isolation

Commit `808b2da` fixed the model, thresholds and [test manifest](../../configs/npr.json) before scoring the independent sample. The 715 training patients supplied the donor bank and three overlapping two-thirds training subsets. Each subset trained four histogram gradient boosting classifiers for beat validity, N, S versus N, and V. Sampling capped long patient/class episodes in expectation and weights reduced patient imbalance. The other 274 historical records and p03890 contributed to development and threshold setting. None of those 990 records contributes independent evidence.

The reservation selected one segment per new patient from segments 1–14 using annotation counts. Each had at least one V and 100 N. Selection prioritized V for 22 patients, then S for 12 and Q for six. Patient IDs and signal hashes were checked against earlier samples. This enriched, single-dataset evaluation does not estimate community prevalence.

- [Feature extraction](../../src/npr_features.py) keeps previous V recoveries protected and never moves, adds or deletes peaks. Templates use the entire recording, including future beats. The pre-QRS window spans 260 to 76 ms before the peak. Timing, amplitude, signal quality and correlation with local N examples provide a P-wave proxy. Direct wave annotations were unavailable.
- The [donor bank](results/npr-templates.json) contains 714 patients with confirmed normal anchors and 617 with confirmed ventricular examples. Each class uses two morphology vectors per donor. Search excludes the current patient and measures the best and third-best distinct donor similarities with polarity invariance.
- The [policy](../../src/npr_policy.py) subtracts model disagreement from supportive logits. It combines local timing, shape, donor evidence and atrial support. The [limits](results/npr-frozen.json) use the maximum unsafe development score across both tolerances plus 0.15 and a zero floor. Where no unsafe example qualifies the limit is zero. These are empirical margins. A correct V lost to X or any scored wrong assignment to N or S counts as unsafe. The repeated morphology route has limited patient diversity and depends on prior PNM behavior.
- [Sensitivity checks](results/npr-results.json) at fixed thresholds removed one explicit score bonus at a time. Removing the donor bonus left 19 fewer false V and three correct X → N on independent patients. Removing the atrial bonus left 52 and seven respectively. Both sets of inputs remain in the trees. These checks isolate only the explicit bonuses.

## Reproduction

See the [patient tables](results/npr-patients.csv), [change ledger](results/npr-changes.csv), [portable trees](results/npr-trees.json) and [physical lead replay](results/npr-replay.json). Replay checks the design case and the top two independent contributors by scored V and X changes, with overlap. Rebuild all PNM caches including confirmation first. Use one numerical thread per process.

```sh
uv run --locked python -m scripts.npr_reserve
uv run --locked python -m scripts.npr_cache
uv run --locked python -m scripts.npr_train
uv run --locked python -m scripts.npr_calibrate
uv run --locked --group deep python -m scripts.npr_reserve --prepare
uv run --locked python -m scripts.npr_cache --held
uv run --locked python -m scripts.npr_report
uv run --locked python -m scripts.npr_sensitivity
uv run --locked --group deep python -m scripts.npr_replay
uv run --locked python -m pytest -q tests/test_npr.py
```

For offline inspection, use the actual patient identifier and sampling frequency. The CSV contains previous and final labels, explicit bonuses and route margins on a 360 Hz timeline. Ineligible routes have negative infinite margins.

```sh
uv run --locked --group deep python -m scripts.npr_review lead.csv --lead ECG --fs 250 --patient icentia-p03890 --output npr.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/), [DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952). Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
