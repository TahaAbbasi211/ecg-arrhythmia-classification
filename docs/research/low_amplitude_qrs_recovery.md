# Low-amplitude QRS recovery and cross-patient retrieval

This offline research experiment starts from the [artifact-aware ventricular detector](artifact_ventricular_detection.md) at `ce12d28`. Commit `b53e9e6` fixed both scoring models, the union of their accepted events, and the [independent sample](../../configs/lqr.json) before testing. The mobile and deployment assets are unchanged.

## Study design

| Group | Patients | Role |
|---|---:|---|
| Historical training | 715 | Fit morphology representatives and the two boosted classifiers |
| Target | 60 | Design and threshold selection for 117 remaining misses |
| Other prior patients | 79 | Additional design and threshold selection |
| Independent | 48 | Final evaluation only |

The 60 and 79 patients had already been studied. The analysis excludes p04558 from all groups. Removing this patient from the preceding 32-patient experiment leaves zero gains there. The new evaluation measures recovery **over** the existing detector, which already incorporates those earlier gains.

The [reservation script](../../scripts/lqr_reserve.py) used annotation counts for segments 1–12 of 112 remaining patients in the preceding screening pool. It selected one segment per person, prioritizing 34 by V count, eight by S count and six by Q count. All had at least one V and 100 N. All 48 passed the signal screen. Selection enriches the sample for V and difficult signals. Absolute precision and recall may differ in other populations.

## Recovery rule

1. [Signal processing](../../src/lqr_features.py) rechecks previous gap candidates and searches for weak complexes using a 104 ms slope-energy window and a threshold relative to the preceding timeline. New peaks must clear existing ones by more than 300 ms. The descriptor combines a centered, detrended waveform and its derivative, normalized separately. The local comparison excludes beats within two seconds. It uses both earlier and later beats.
2. [Prototype learning](../../scripts/lqr_train.py) compresses up to 48 examples per patient and class into two polarity-aligned representatives. The [bank](results/lqr-bank.json) includes 623 V donors and 715 negative donors. [Retrieval](../../src/lqr.py) excludes the query patient and retains one similarity per donor per class. It compares the best and third-best distinct matches for V against negative examples.
3. [Calibration](../../scripts/lqr_calibrate.py) fits separate classifiers with and without the four retrieval features. The fit downweights patients with many examples and balances the binary labels. For each [route](../../src/lqr_policy.py), the cutoff is at least the design floor and otherwise exceeds the worst patient-level negative score rounded up to 0.01 by 0.10. Only V matches at both tolerances count as positive. Each eligible patient contributes at most one unit for coverage and one for the fraction of their eligible V recovered. A route needs gains in at least two calibration patients.
4. The combined detector accepts a change if either branch accepts it. This can add V peaks or change an N, X or review call to V. It cannot change existing S, V or F calls. [Frozen thresholds](results/lqr-frozen.json) are empirical. The coupled and stable gap routes had zero eligible negative controls in calibration. Their cutoffs rely on design floors. The union has no formal risk guarantee.

## Outcomes

A one-to-one matcher recomputes every changed timeline at ±100 and ±150 ms. Misses stay in the recall denominator. As in AVD, extra predictions inside coverage count as false positives. Q matches and predictions outside coverage are unscored. The comparator counts match the preceding patient ledger at both tolerances.

| Group at ±100 ms | Correct V before → after / references | V false positives | V precision | V recall | Patients helped |
|---|---|---:|---|---|---:|
| Target | 2,007 → 2,011 / 2,139 | 2,746 | 42.226 → 42.275% | 93.829 → 94.016% | 2/60 |
| Other prior patients | 1,413 → 1,420 / 1,616 | 1,462 | 49.148 → 49.271% | 87.438 → 87.871% | 4/79 |
| Independent | 369 → 376 / 422 | 822 | 30.982 → 31.386% | 87.441 → 89.100% | 2/48 |

At ±150 ms the 48-patient sample again gained seven V with 798 false V before and after. Precision rose from 31.620% to 32.027%. Recall was unchanged from the ±100 ms evaluation. In the 60-patient group the model again recovered four V, with 2,656 false V. In the 79-patient group it again recovered seven with 1,376 false V.

### What the detector recovered

* **Target.** Four of the 117 misses were recovered, three in p09191 and one in p02294. All four were low-amplitude gap candidates. The 113 remaining cases comprise 53 N calls, 33 X calls, six referrals and 21 missing peaks. Fifteen V called S remain outside the 117-case objective. Of the 113, 47 had no matching candidate, 43 failed eligibility and 23 were rejected by the decision rule.
* **Independent.** Sixteen of 48 patients had missed V. Six had a V without a peak. Of 13 such events, seven were recovered, six in p01313 and one in p06728. The recovered waveforms measured 22–38% of local median amplitude. All were already proposed by the earlier gap search. The wider search added no confirmed recovery here. Of the remaining 46 V errors, 22 are N calls, nine referrals, nine S calls and six missing peaks.
* **Sensitivity.** The paired [patient analysis](results/lqr-sensitivity.json) shows that removing p01313 leaves one extra V. Mean patient recall increased by 2.08 percentage points. The middle 95% of 20,000 patient bootstrap samples ranged from 0 to 5.31 percentage points for pooled recall gain and 0 to 1.31 for pooled precision gain. These descriptive intervals include zero. Patient concentration remains substantial.
* **Ablation.** Local, retrieval and combined approaches recovered the same seven independent V and the same four target V. The prior 79 yielded seven, six and seven, respectively. Training yielded 355, 352 and 374. The larger union gain in training did not establish an independent benefit from retrieval.

N and S precision and recall were unchanged on the 48 independent, 60 target and 79 other prior patients. There were no F reference beats. The findings cannot establish non-inferiority for future patients. This experiment evaluates recovery only. Reducing the remaining false V requires a separate intervention.

### Second independent evaluation

After observing the concentration in p01313, commit `79ed484` [reserved 24 other patients](../../configs/lqr-replication.json) with the largest remaining V counts, breaking ties by S count and segment name. The model, thresholds and merge rule stayed fixed. The [replication](results/lqr-replication.json) includes the raw replays for both changed patients, p04570 and p05068.

At ±100 ms each branch recovered one missing peak in each patient. V recall increased from 102/109 (93.578%) to 104/109 (95.413%). V precision increased from 5.457% to 5.559%. There were 1,767 false V in each arm, including 1,519 in p03890 alone. At ±150 ms the same two beats were recovered with 1,761 false V throughout. N and S performance was unchanged and F had no references.

Across [both independent sets](results/lqr-pooled.json) at ±100 ms, four of 22 patients with V misses benefited. Nine of 60 missed V were recovered, all missing peaks. Correct V increased from 471 to 480 of 531 and false V stayed at 2,589. Recall rose from 88.701% to 90.395% and precision from 15.392% to 15.640%. Three recoveries in three patients remained after excluding p01313. Pooling is descriptive since the second sample was selected after the first evaluation. The biggest remaining sources of error merit separate investigation. Of the 51 misses, 23 came from p04229 (14 N calls and nine referrals). Of the 2,589 false V, 2,359 matched N.

## Reproduction and audit trail

The [main report](results/lqr-results.json) includes confusion matrices and class metrics. See the [patient ledger](results/lqr-patients.csv), [changed calls](results/lqr-changes.csv), [baseline V errors](results/lqr-misses.csv) and [stage of rejection or recovery](results/lqr-stages.csv). The [raw replay](results/lqr-replay.json) covers all eight changed patients outside training and two unchanged independent controls. Each replay recomputes predictions from the physical lead and verifies the previous timeline and exact changed positions.

Rebuild both [AVD evaluation caches](artifact_ventricular_detection.md) first. Use one numerical thread per process. The reservation scripts verify existing selections. Run the independent evaluations only after training and calibration.

```sh
uv run --locked python -m scripts.lqr_reserve
uv run --locked --group deep python -c "from scripts.lqr_reserve import held; from scripts.avd_cache import prepare,cache; records=held(); prepare(records); cache(records)"
uv run --locked python -m scripts.lqr_cache
uv run --locked python -m scripts.lqr_train
uv run --locked python -m scripts.lqr_calibrate
uv run --locked python -m scripts.lqr_cache --held
uv run --locked python -m scripts.lqr_report
uv run --locked python -m scripts.lqr_failures
uv run --locked python -m scripts.lqr_sensitivity
uv run --locked --group deep python -m scripts.lqr_replay
uv run --locked python -m scripts.lqr_replication --reserve
uv run --locked --group deep python -m scripts.lqr_replication
uv run --locked python -m scripts.lqr_pooled
uv run --locked python -m pytest -q tests/test_lqr.py
```

For offline inspection, use the actual patient identifier to exclude that patient's prototypes. Supply a physical lead CSV, sampling rate and unused output path. Reported peak positions use 360 Hz.

```sh
uv run --locked --group deep python -m scripts.lqr_review lead.csv --lead ECG --fs 250 --patient icentia-p01313 --output lqr.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/), [DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952). Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
