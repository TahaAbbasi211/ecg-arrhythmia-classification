# Adaptive retrieval weighting and patient-level calibration

The [previous verification study](low_amplitude_verification.md)
left four V beats labeled S in its independent sample. Those
three patients informed this design and are now development cases.
All four errors were corrected at both ±100 and ±150 ms. This
stage operates on existing S calls. It does not locate missing
beats or change the deployed classifier.

## Resolution of the four design cases

| Patient | Peak at 360 Hz | Evidence used | Retrieval weight | Final score | Limit |
| --- | ---: | --- | ---: | ---: | ---: |
| p00433 | 79,037 | Repeated QRS | 0.059 | 2.414 | 2.34 |
| p00433 | 443,496 | Repeated QRS | 0.071 | 2.447 | 2.34 |
| p00633 | 102,919 | Broad QRS | 0.537 | 2.270 | 1.87 |
| p03534 | 477,515 | Large QRS | 0.049 | 3.139 | 2.09 |

In p00433, two locally recurring complexes had 70 and 40 other
matching V proposals. The archive strongly favored other classes.
Weighting reduced the two negative contrasts from −0.926 and −0.958
to about −0.055 and −0.068. In p00633 the broad complex had a
relative width of 1.83, 22 compatible V proposals and a nearly
compensatory pause. In p03534 a long pause and irregular timing had
excluded the beat before retrieval. A separate morphology rule found
a complex 2.53 times the local amplitude with 16 matching V proposals.
The other four S calls in this record stayed unchanged.

## Decision and calibration

* The classifier examines the residual S calls after the frozen
  [earlier stage](results/lav-frozen.json). It reuses the same
  [donor bank](results/lav-bank.json), excluding the query patient.
  No design case or new patient contributes to the bank. No reference
  labels or patient identifiers enter the fusion scores.
* The global contrast is the smaller of the N and S donor distances
  minus the V distance. Each distance averages three distinct donors.
  The weight declines with the V distance and with agreement between
  the local template and repeated V proposals. This prevents a distant
  archive from dominating recurring local shapes.
* All routes require usable signal quality, at least 25 normal anchors
  and short coupling followed by a pause. The repeated and broad
  routes require stable intervals and timing-compatible V proposals.
  Repeated morphology emphasizes correlation, support, changes in QRS
  slope and timing. The broad route adds relative width. The large
  route admits a longer pause when amplitude, width and several close
  V matches support it. Proposal labels are model outputs and can
  share errors.
* For each route the final score adds the weighted contrast to local
  evidence and subtracts `0.16 × log(1 + m)`, where `m` counts all
  residual S calls for that patient in this recording. This empirical
  adjustment makes corrections harder when there are many chances for
  a false change. The method uses a full recording, including future
  beats.
* [Calibration](results/arf-frozen.json) excluded the three design
  patients and used 299 other patients with residual S calls.
  All events without V confirmation at both tolerances, including
  unscored events, count as negatives. For each route, take each
  patient's largest eligible negative score. Round the worst of those
  maxima up to a hundredth and add 0.10. An automatic correction
  requires strict exceedance. The audit field `tail` is
  `(1 + number of maxima at least as large as the score) / (1 + number of patients contributing maxima)`. It is an empirical rank.
  It does not estimate the probability of a V beat.

Only nine, nine and six patients contributed eligible negatives to
the repeated, broad and large routes. Limits and fusion coefficients
were developed retrospectively. The small samples cannot establish
a population risk bound.

## Development comparison

The previous 461 development and 26 evaluation patients now form
one set of 487. Of 12,940 residual S calls from 302 patients, 65
passed at least one route gate. Seven changes in five patients
matched V at both tolerances. The three changes outside the design
cases came from p04397 (one) and p05581 (two).

| Variant at fixed thresholds | V recovered | True S lost | N moved to V | Unscored changes |
| --- | ---: | ---: | ---: | ---: |
| Fixed retrieval weight of one | 4 | 0 | 0 | 0 |
| Local evidence alone | 7 | 0 | 0 | 0 |
| Without the S count adjustment | 19 | 20 | 2 | 5 |
| Additional 0.10 margin | 5 | 0 | 0 | 0 |
| Adaptive fusion | 7 | 0 | 0 | 0 |

Adaptive weighting improved on a fixed retrieval weight. Local-only
decisions also recovered the same seven V beats. This comparison
does not establish a benefit over local evidence alone.

With upstream decisions fixed, removing each of the 272 donors in
turn from the new retrieval stage retained all seven corrections
and added no unsafe ones. A separate leave-one-patient-out threshold
refit with the bank held fixed recovered three V outside the design
cases with no unsafe change. Both are sensitivity checks on reused
development data.

| Development metric at ±100 ms | Previous | Adaptive |
| --- | ---: | ---: |
| V called S | 110 | 103 |
| S precision | 10,043/11,376 (88.28%) | 10,043/11,369 (88.34%) |
| S recall | 10,043/43,539 | 10,043/43,539 |
| N recall | 212,632/1,846,926 | 212,632/1,846,926 |
| V recall | 6,437/52,551 (12.25%) | 6,444/52,551 (12.26%) |
| V precision | 6,437/6,640 | 6,444/6,647 |

Excluding the design cases leaves three additional V across two patients.
Paired patient bootstrap intervals for changes in S precision and V
recall then include zero (10,000 draws, seed 42). In p03534 only one
of 67 V was recovered. Many errors involve missed peaks or unresolved
beats outside this stage's scope.

## Independent test

Commit `e98fd6a` fixed the weights, calibration and selection code before
new scoring. The [screen](../../configs/arf.json) used distinct Icentia11k
s00 patients and excluded prior waveform hashes. The previous selection
rule used annotations to enrich for short-long ventricular cycles
and S controls. Of 64 mixed, 72 ventricular and 24 control records,
three, ten and one respectively met the original criterion of fewer
than ten detected peaks per minute. All 14 entered evaluation.
This enriched sample cannot estimate population prevalence.

Seven patients had S calls. No route opened on any of the 22 calls,
four of which were unscored. Both classifiers achieved S precision
of 7/18 (38.89%), S recall of 7/32, V recall of 292/1,091 (26.76%)
and N recall of 7,990/53,443. All new confusion matrices were identical
at both tolerances. **No independent improvement was observed.**

All seven new V-to-S errors were in p09482. The refined QRS correlations
exceeded 0.99 but the fraction of compatible V proposals was only
0.175–0.184, below the 0.35 required by the stable-timing routes.
Local normal correlations were 0.944–0.972, above the 0.93 ceiling
on the large-complex route. Neither a higher retrieval weight nor a
lower final score threshold alone could admit these beats. These
observations are descriptive. No thresholds were refit on this patient.

## Evidence and reproduction

The [matrices and comparisons](results/arf-results.json),
[patient counts](results/arf-patients.csv) and [event ledger](results/arf-events.csv)
cover both matching tolerances. Every V-to-S error and every automatic
change appears in the ledger. The previous S column was checked
against aligned references. New records also underwent full rematching.
Missed and unresolved references remain in recall denominators.
Q and unmatched calls outside annotation coverage are unscored.

The [raw replay](results/arf-replay.json) reproduced all peaks, labels
and change times in the five affected patients, with no changes in
four historical INCART impulse controls. Their 134 F references
remained unresolved (19) or missed (115). No Icentia F references
were available. F performance remains unverified.

Rebuild [previous caches](low_amplitude_verification.md) first.
The offline review command uses one physical lead and an accurate
patient ID for donor exclusion. Deployment and mobile assets are unchanged.

```sh
uv run --locked python -m scripts.arf_cache
uv run --locked python -m scripts.arf_train
uv run --locked --group deep python -m scripts.arf_data
uv run --locked python -m scripts.arf_report
uv run --locked --group deep python -m scripts.arf_replay --development
uv run --locked --group deep python -m scripts.arf_replay
uv run --locked python -m pytest -q tests/test_arf.py
uv run --locked --group deep python -m scripts.arf_review lead.csv --lead ECG --fs 250 --patient icentia-p00433 --output review.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
