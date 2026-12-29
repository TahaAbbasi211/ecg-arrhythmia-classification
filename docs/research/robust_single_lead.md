# Recovering missed single-lead ECG peaks

The targeted S policy added 54 correct S classifications and two
incorrect ones across two new Icentia samples. Four of 112 patients
benefited. The two samples have different selection criteria and
are reported separately. Both intervals for recall gain include zero.
The experiment remains offline and the deployed detector and classifier
are unchanged.

## Classification at ±100 ms

| Sample | Eligible / patients | Correct S before → after | S recall | S precision | Extra incorrect S | Covered false peaks |
|---|---:|---:|---:|---:|---:|---:|
| Consecutive | 8 / 80 | 1,016 → 1,017 | 30.46% → 30.49% | 48.71% → 48.73% | 0 | 72,258 → 72,158 |
| S-enriched | 3 / 32 | 4,487 → 4,540 | 49.77% → 50.36% | 88.40% → 88.48% | 2 | 15,981 → 15,971 |
| Development replay | 11 / 92 | 5,971 → 6,564 | 39.57% → 43.50% | 79.76% → 80.79% | 46 | 63,858 → 63,792 |

* Consecutive patients had 3,335 reference S beats. Only nine were in
  the eight eligible records. The additional correct call was on p00551.
  The paired interval for recall gain was 0 to 0.17 percentage points.
* The enriched group had 9,015 reference S beats, including 184 in
  eligible recordings. The gains were 1, 24 and 28 on p00577, p00664
  and p00676. Both new incorrect calls were N beats on p00676.
  The recall gain interval was 0 to 1.86 percentage points.
* At ±150 ms both new groups retained the same net changes in correct
  and incorrect S counts. At both tolerances the N, V and F prediction
  columns and class support stayed identical for each patient under
  the targeted and selective policies. No new patient had an increase
  in covered false peaks with either policy at ±100 ms.
* Development results are concentrated. Of 593 additional correct
  S calls, 445 came from p00259. The targeted route added 37 incorrect
  S calls on p00018 alone. Its overall precision gain coexists with
  patient-level errors.

## Detection and verification

The following counts cover the eleven eligible **new** recordings
only. A peak match includes N, S and V regardless of predicted class.
Covered false peaks are unmatched detections within annotation coverage.
These are distinct from incorrect S classifications.

| Route | Matched peaks on 8 consecutive | Covered false peaks | Matched peaks on 3 enriched | Covered false peaks |
|---|---:|---:|---:|---:|
| Previous | 6 | 191 | 0 | 12 |
| Simple clipping | 18,172 | 5,426 | 15,214 | 390 |
| Robust normalization and redetection | 22,297 | 11,300 | 15,258 | 621 |
| Verified additions with full class calls | 20,251 | 132 | 14,317 | 11 |
| Selective detection including unresolved calls | 16,878 | 95 | 13,630 | 4 |
| Targeted S additions only | 7 | 91 | 55 | 2 |

Selective detection yielded **30,502 additional matches** with 104
fewer covered false peaks. Most extra detections remain unresolved.
Automatic S decisions are identical to the targeted policy. The targeted
policy reduced covered false peaks by 110 and all unmatched detections
by 170 across the two new samples. Most baseline errors occur outside
eligible recordings and remain in the full-sample totals.

The higher-yield verified route added 85 correct S and 29 incorrect
S on enriched patients, lowering S precision to 88.09%. In development
it lowered V precision from 71.35% to 71.12%. The targeted policy
keeps the existing N and V calls and does not address their misses.

## Separate F challenge

The [INCART controls](results/rsn-controls.json) used lead I from four
historical held subjects with at least ten fusion annotations in their
highest-F record (I18, I74, I35 and I62). There were 134 F references.
The native inputs did not trigger rescue. An artificial challenge set
one sample at 0.5 s and then once per second through 7.5 s to 400
in the physical signal. This activated all four records. The original
and targeted routes produced identical class counts on each input.
Selective detection recovered 19 F peak locations at ±100 ms on the
corrupted recordings. No route classified any F correctly even on
native controls. These data cannot establish preservation of useful
F sensitivity. The controls are separate from new-patient validation.
See the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).

## Method

The comparator is the [extended alignment study](cross_patient_alignment.md)
with single-lead input repeated to fit the established interface. Repeating
a channel provides no independent lead confirmation. All processing is
offline. The new path uses the raw ECG and model decisions alone.

1. Check for fewer than ten retained peak detections per minute and
   evidence of extreme amplitude or jumps. Recordings without both
   conditions keep the entire previous timeline. Flat or fully masked
   traces receive no rescue.
2. Centre by the record median and divide by the 98th minus 2nd
   percentile. Mark excursions beyond four such widths and jumps
   greater than one width. Interpolate over the marked samples with
   60 ms margins, remove a 650 ms moving mean and apply a bounded
   hyperbolic tangent. Run the existing detector and classifier again.
3. Veto candidates within 250 ms of marked samples. Require 8–32 Hz
   RMS in the central ±60 ms to be at least three times that at
   100–200 ms, a peak magnitude of at least 0.08 and central energy
   at least 30% of total 3–40 Hz energy in ±200 ms. Require five
   neighbours with cosine similarity at least 0.90 in the central
   waveform. Search eight candidates in each direction within 12 s.
4. Protect all classified events. Suppress a connected group of
   old detections spaced at most 300 ms apart only if every member
   was unresolved (X) and inside the veto region. A new peak must
   be more than 300 ms from every old peak. This prevents competing
   matches to the same reference at either evaluation tolerance.
5. The primary **targeted** route accepts a verified S call after
   checking local timing. With at least 21 verified candidates, the
   preceding and following RR intervals must be below 0.75 and at
   least 0.95 times the local 21-interval median respectively, with
   a sum at most twice that median. The preceding interval must be
   at least 250 ms, the following at most 1.5 s and the median at
   most 1.25 s. Other new calls stay excluded.

The **selective** detector also emits unresolved X for extra strong
candidates with contrast ≥5, at least ten neighbours and energy
fraction ≥0.40. These count as detections and earn no class credit.
The exploratory **verified** timeline retains the full classifier
output on every verified addition. The **normalized** comparison
uses the cleaned grid alone. The simpler clipping comparison repeats
the previous detector experiment without class predictions. It clips
at four percentile widths on either side of the raw median.

## Evaluation

* The earlier 92 patients informed development. The consecutive sample
  uses all 80 s00 recordings from p00480 through p00559. The enriched
  sample uses the 32 highest S counts among 180 further IDs from p00560
  through p00739, breaking ties by ID. Both new cohorts have disjoint
  IDs and raw waveform hashes. The enriched sample estimates performance
  under selection for S burden. It cannot estimate population prevalence.
* Commit `815ef9b` locked the consecutive manifest. Commit `cc0aa59`
  fixed the additional patient list, detection rules and classification
  policies before scoring new outcomes. Data selection and intermediate
  signal processing are separate from outcome scoring.
* Match each sorted timeline one-to-one at ±100 ms, repeated at ±150 ms.
  Each unmatched peak is counted, with a separate count inside coverage
  bounded by reference events no more than two seconds apart. Only the
  latter extras enter class scoring. Q participates in matching and
  supplies no class credit or penalty. Missed references, X and review
  calls stay in recall denominators. Compare the N, V and F prediction
  columns for every patient and tolerance. No F reference is available
  here, so F sensitivity cannot be assessed.
* The [per-record counts](results/rsn-records.json) store the original
  on every patient and the alternative timelines only where eligible.
  The [summary](results/rsn-summary.json) includes patient-level changes,
  class confusion matrices and paired 95% percentile intervals for
  pooled S recall gains from 10,000 patient resamples. Resamples without
  S support are omitted. These are exploratory intervals.

## Reproduction

Rebuild the previous study's local feature caches for the original
92 participants. The controls also require the local INCART dataset. Use a clean runs directory for new baseline caches.
Raw ECGs, temporary features and audit CSV files stay outside Git.

```sh
uv run --locked python -m scripts.rsn_data
uv run --locked python -m scripts.rsn_stress
uv run --locked --group deep python -m scripts.rsn_baseline
uv run --locked --group deep python -m scripts.rsn_baseline --stress
uv run --locked --group deep python -m scripts.rsn_candidates
uv run --locked --group deep python -m scripts.rsn_candidates --confirmation
uv run --locked python -m scripts.rsn_report
uv run --locked --group deep python -m scripts.rsn_controls
uv run --locked python -m pytest -q tests/test_rsn.py
uv run --locked --group deep python -m scripts.rsn_review lead.csv --lead ECG --fs 250 --patient icentia-p00178 --output audit.csv
```

The CSV audit uses the targeted policy by default. Pass
`--policy selective` or `--policy verified` to inspect alternatives.
Peak positions are in samples at 360 Hz. The decision column marks
excluded candidates. Signal evidence refers to the normalized pass.

Data credit goes to Tan et al. (2022), [Icentia11k Single Lead
Continuous Raw Electrocardiogram Dataset v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
The source is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
These derived evaluation counts describe single-lead research experiments.
