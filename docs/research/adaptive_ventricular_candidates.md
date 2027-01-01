# Adaptive ventricular candidates and uncertainty gating

The revised rule recovered **67 of 254** known ventricular beats called S in
two design recordings. Both influenced the feature choices and limits.
The comparison starts at the [guarded narrow QRS baseline](rhythm_conditioned_ventricular_detection.md).
All measurements are offline, using the native single lead and future beats.

| Development recording | Previous V called S | Entered candidate set | Confirmed corrections | Remaining |
| --- | ---: | ---: | ---: | ---: |
| p01103 | 233 | 201 | 52 | 181 |
| p07389 | 21 | 21 | 15 | 6 |
| Total | 254 | 222 | 67 | 187 |

The previous candidate filter admitted none of these errors. The new
filter still missed 32 in p01103. Another 155 across the two recordings
entered the candidate set and retained S. The revised decisions matched
V at both ±100 ms and ±150 ms.

## Method

The [reconstructed timelines](../../scripts/amv_cache.py) preserve all
peak times and earlier corrections. Only residual S calls may change to V.
The [input features](../../src/nqr_features.py) compare each beat to
nearby regular beats in the same recording. Query beats are excluded from
the normal reference and from ventricular and normal proposal pools.
Timing-matched ventricular proposals can contain errors.

The [new verifier](../../src/amv.py) uses four overlapping routes.

* Recurrent complexes have a narrow derivative-energy width and a QRS
  close to the local normal waveform. In p01103 the median QRS correlation
  among the 233 errors was 0.977. The route checks early coupling,
  repeated shape and timing, and either another short interval or a pause.
* Amplified complexes have a large amplitude relative to the local median,
  a pause and matching ventricular evidence. The median amplitude ratio
  of the 21 errors in p07389 was 2.13.
* Supported complexes differ from the normal QRS and have closely matching
  V proposals without competing high-correlation normal matches.
* Isolated complexes have fewer than six similar beats. They require a
  stable neighboring rhythm and an advantage over normal matches.

The maximum coupling ratio falls with local RR variability. The recurrence
requirement scales with the square root of the number of regular beats,
with bounds for short and long recordings. A candidate has four signed
margins for timing, morphology, recurrence or template agreement, and
signal quality. Each is the weakest standardized check in that view.
Subtract a larger uncertainty penalty for noisy beats, variable rhythm
and limited evidence. Accept the best eligible route only if its weakest
margin exceeds the penalty plus the route limit. Missing or nonfinite
features cause abstention. Abstention keeps the original prediction.

These are explicit decision rules on patient-relative features. The
uncertainty penalty is a sensitivity allowance without a probabilistic
interpretation. The [calibration](../../scripts/amv_freeze.py) treats
everything except a V at both tolerances as a control, including
unscored cases. Each route limit is the larger of zero and its largest
control margin rounded up to 0.01 plus 0.05. All four initial limits
were zero. The constants inside the margins were chosen during development.
There is no inference-time access to reference labels or patient-specific
threshold tables.

## Sequential comparisons

The [first freeze](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/0d3aa3a)
fixed the [decision limits](results/amv-frozen.json) and
[60 patient IDs](../../configs/amv.json) after 282 earlier native
recordings became development data. The selection used previously
screened s00 class counts, taking 24 mixed cases, 28 additional cases
ranked by short-long V burden and eight V-free S controls. This enriched
sample cannot establish population prevalence. The split excludes earlier
native patients and the upstream donor lists. The evaluation checks
patient IDs and waveform hashes for overlap between cohorts.

| Initial rule at ±100 ms | Development | First comparison |
| --- | ---: | ---: |
| Residual S calls | 5,561 | 592 |
| Baseline V called S | 921 | 90 |
| V errors eligible under previous filter | 100 | 0 |
| V errors eligible under new filter | 313 | 35 |
| Patients with eligible V errors, previous → new | 9 → 21 | 0 → 6 |
| Correct V recoveries | 84 | 19 |
| Patients with corrections | 11 | 2 |
| Other changes | 0 | 1 N |
| S precision | 39.85% → 40.64% | 43.67% → 45.95% |
| V recall | 88.35% → 88.66% | 82.31% → 82.57% |

Without the uncertainty penalty, the first comparison would have changed
25 V and two N. With it, 18 V were recovered in p03768 and one in p07370.
One N in p03768 moved from an incorrect S call to an incorrect V call.
This contributed a new V false positive. Both paired patient bootstrap
intervals for S precision gain and V recall gain included zero.
Outside the two design recordings the development candidate count for
true V fell from 100 to 91, even as the number of patients represented
increased from nine to 19. Some former candidates were excluded.

The [second freeze](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/0725683)
raised the supported route limit to 0.15 and reserved
[32 additional patients](../../configs/amv-confirmation.json) before
scoring them. These comprise eight mixed cases, 20 additional ventricular
cases and four controls. Only this last cohort independently tests
the revised decision. All three groups remain separate in the report.

## Revised decisions and independent result

| Metric at ±100 ms | Development (282) | First comparison (60) | Confirmation (32) |
| --- | ---: | ---: | ---: |
| V called S, previous → revised | 921 → 838 | 90 → 74 | 91 → 91 |
| Corrected V beats | 83 | 16 | 0 |
| Patients helped | 11 | 2 | 0 |
| S precision | 39.85% → 40.63% | 43.67% → 45.48% | 32.58% → 32.58% |
| V recall | 88.35% → 88.66% | 82.31% → 82.53% | 86.39% → 86.39% |
| Correct N | 1,134,796 | 237,853 | 125,054 |
| Correct S | 1,716 | 176 | 58 |

The revised threshold withheld the erroneous change in p03768 along
with three correct recoveries there and one development recovery in p00965.
The first comparison retained 15 corrections in p03768 and one in p07370.
These retrospective results are concentrated in one patient. Precision
and recall for N, S and V showed no patient-level decrease at either
tolerance in the revised comparisons. The number of patients with at
least one correctly predicted V stayed constant in every cohort.

In the final sample five people accounted for 91 V-to-S errors. Six
of 243 residual S predictions reached verification. Five were true V
in three people, up from one in one person with the previous filter.
All six were withheld. Removing the uncertainty penalty alone would
have recovered one V in p06187. That same ablation would have introduced
two false V calls on the first 60 patients.

| Confirmation patient | V called S | Entered candidate set | Corrected |
| --- | ---: | ---: | ---: |
| p06187 | 36 | 2 | 0 |
| p01278 | 33 | 1 | 0 |
| p08734 | 19 | 2 | 0 |
| p07733 | 2 | 0 | 0 |
| p08287 | 1 | 0 | 0 |

**The revised rule did not demonstrate independent recovery.** Candidate
generation excluded 86 of 91 errors before the final margin check.
Identical predictions in the confirmation cohort provide no estimate
of the error rate when corrections occur. Icentia
supplied no F references here, so F preservation remains unverified.
Production and mobile assets remain unchanged.

### Where candidates were lost

The [post hoc audit](results/amv-misses.json) uses the ±100 ms reference
and only describes V errors excluded before verification. Counts can
overlap. The thresholds stayed frozen.

* In p06187, 24 of 34 excluded beats had local QRS correlation between
  0.90 and 0.925. Neither the supported nor the recurrent shape test
  admits this interval. The median timing-matched V correlation
  across the 34 beats was 0.995.
* In p01278, two of 32 excluded beats had invalid features. Of the 30
  valid beats, 16 had at least one adjacent QRS correlation at or
  below 0.80. Their median width across all 30 was 100 ms.
* In p08734, all 17 excluded beats had a best timing-matched V
  correlation at or below 0.86, including cases with no match.

These observations support testing a continuous shape score and a
separate retrieval method for weak matches on newly reserved patients.

## Verification and reproduction

[Initial results](results/amv-results.json), the
[initial decision ledger](results/amv-events.csv) and
[patient table](results/amv-patients.csv) preserve the incorrect change.
The [revised comparison](results/amv-final.json),
[decision ledger](results/amv-final-events.csv) and
[patient table](results/amv-final-patients.csv) cover all three cohorts.
The ledgers give every residual S decision including abstentions. When
several routes match, they show the route with the best final margin.
The raw column in the JSON counts decisions with the uncertainty penalty
removed, in N, S, V, F, Q and unmatched reference order.

The audit checks the previous matrices against the preceding experiment
and rematches the native timeline at both tolerances. It retains missed
and unresolved beats in recall denominators. Unmatched calls outside
annotation coverage and Q are unscored. For the revised comparison,
earlier rows with no eligible beat are reused. The [physical lead replay](results/amv-replay.json)
checks both decisions on earlier changed patients and both targets.
The [confirmation replay](results/amv-final-replay.json) covers all three
patients with eligible beats in the last cohort. Replay uses only the signal and identifier,
then compares the timeline and changed peaks to the offline records.

Start with the [preceding study](rhythm_conditioned_ventricular_detection.md)
and its caches. The review command takes one named physical lead.

```sh
uv run --locked --group deep python -m scripts.amv_data
uv run --locked python -m scripts.amv_cache
uv run --locked python -m scripts.amv_freeze
uv run --locked python -m scripts.amv_held
uv run --locked python -m scripts.amv_report
uv run --locked --group deep python -m scripts.amv_confirmation
uv run --locked python -m scripts.amv_final
uv run --locked python -m scripts.amv_misses
uv run --locked --group deep python -m scripts.amv_replay
uv run --locked --group deep python -m scripts.amv_replay --confirmation
uv run --locked python -m pytest -q tests/test_amv.py
uv run --locked --group deep python -m scripts.amv_review lead.csv --lead ECG --fs 250 --patient icentia-p01103 --output evidence.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
