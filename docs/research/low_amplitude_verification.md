# Low-amplitude QRS verification and cross-patient morphology retrieval

The research classifier corrected **all four prior V-to-S errors** in
three patients. These cases informed development. The frozen classifier
corrected **none of four different errors** in three of 26 newly eligible
patients. This work has no deployment or mobile asset changes.

## Changes on the prior evaluation cases

| Patient | Route | V-to-S errors before and after | Correct V / reference V before and after |
| --- | --- | ---: | ---: |
| p06293 | Atypical QRS | 2 → 0 | 29/107 → 31/107 |
| p08616 | Recurrent shape | 1 → 0 | 4/798 → 5/798 |
| p09998 | Low amplitude | 1 → 0 | 0/82 → 1/82 |

These patients were excluded from the donor archive and threshold fit.
The design used their waveforms and errors, so the table measures
recovery of known cases. Pooled S precision across the three increased
from 6/12 to 6/8. All six true S calls remained. The earlier
[p00705 corrections](ventricular_verification.md) also remained.

The local amplitude ratio in p09998 was 0.444 with the new template.
A neighboring N beat had a ratio of 0.459 and nearly identical template
agreement. Only the V cleared the final cutoff. The two p06293 cases had
zero V matches under the earlier strict shape test. The expanded search
used 54 and 51 timing-compatible V proposals, respectively. Their
refined correlations were 0.911 and 0.828. For p08616 the local
correlation rose from 0.951 to 0.966 after expansion.

## Development and ablation

All 461 patients from the [two earlier studies](ventricular_verification.md)
now form one development set. Of 12,898 remaining S calls from 290
patients, 90 passed a route gate. The full policy changed eight calls
across six patients. Every change matched V at both ±100 and ±150 ms.
The four other corrections came from p05428 (two), p05581 and p06789.
Two patients gained their first correct V. Results below use ±100 ms.

| Metric | Earlier verification | Full policy |
| --- | ---: | ---: |
| V called S | 114 | 106 |
| S precision | 10,015/11,346 (88.27%) | 10,015/11,338 (88.33%) |
| S recall | 10,015/43,481 | 10,015/43,481 |
| V recall | 5,984/49,150 (12.17%) | 5,992/49,150 (12.19%) |
| V precision | 5,984/6,157 | 5,992/6,165 |
| N recall | 190,096/1,747,198 | 190,096/1,747,198 |

| Comparison at fixed limits | V recovered | True S lost | N moved to V | Unscored changes |
| --- | ---: | ---: | ---: | ---: |
| Without retrieval | 8 | 7 | 2 | 2 |
| Original local seeds only | 8 | 1 | 0 | 0 |
| Full policy with limits raised by 0.05 | 4 | 0 | 0 | 0 |
| Full policy | 8 | 0 | 0 | 0 |

Removing the three design patients leaves four gains. The paired
patient bootstrap intervals for both S precision and V recall gains
then include zero (10,000 draws, seed 42). The ablations use the same
limits to isolate changes in decisions. No independent gain can be
inferred from those comparisons.

## New patients

The [screen](../../configs/lav.json) excluded prior patients and repeated
waveform hashes. It reused the earlier Icentia11k s00 selection protocol
on the remaining pool. Reference burdens selected 64 mixed S/V records,
72 further V records and 24 S controls. Of these, 14, 11 and one,
respectively, had fewer than ten original detections per minute.
All 26 entered scoring. Thirteen had S calls. The enriched sample
cannot estimate population prevalence.

Only three of 50 S calls passed the local gates. None cleared the
final thresholds. Both versions achieved S precision of 28/38
(73.68%), S recall of 28/58, V recall of 445/3,401 and N recall of
22,536/99,728. Twelve S calls were unscored. The entire confusion
matrix was unchanged for every new patient at both tolerances.

* Both errors in p00433 had strong local agreement but large negative
  retrieval contrasts. The low-amplitude case passed the local-only
  cutoff. The other failed even without retrieval.
* In p00633 the combined score was 1.3877 against a limit of 1.39.
* In p03534 timing and displacement were outside the entry criteria
  and no additional template members were available.

A [post-hoc disagreement list](results/lav-disagreement.csv) flags
cases that passed without retrieval and were withheld by the full
policy. The two new flags were confirmed V in p00433 and p00633.
The 11 development flags comprised seven S, two N and two unscored
calls. These are review candidates only. No human adjudication or
automatic improvement is counted. The thresholds remained unchanged
after viewing new outcomes.

## How the offline classifier works

1. Start with residual S calls on the previous fixed peak timeline.
   The low-amplitude detector searches ±40 ms around each proposal
   for the strongest 40 ms slope-energy window on a 3–38 Hz signal.
   It compares that energy with the flanks and peak-to-peak amplitude
   with up to 64 nearby regular N proposals. It can verify weak
   detections but cannot add absent peaks or resolve rejected calls.
2. Find other premature beats with compatible coupling and pause
   intervals. Align at up to ±12 ms. Take a median of up to 12
   upstream V proposals and add at most that many neighbors agreeing
   with the query and seed template. Exclude the query itself.
   Expansion is a single pass. Earlier predictions can share errors.
   A case with no timing-compatible V seeds cannot pass.
3. Encode the normalized QRS and departure from the patient's normal
   template in 32 bins, plus nine morphology and timing features.
   The [archive](results/lav-bank.json) contains 589 N, 1,459 S and
   72 V examples from 272 development patients, capped at 12 examples
   per patient and class. Labels must agree at both tolerances.
   Exclude the query patient. Average the nearest distance from each
   of three distinct donors per class. Add the smaller N or S distance
   minus the V distance to each local score. This contrast can veto
   local evidence. All four target contrasts were negative.
4. Apply the [frozen limits](results/lav-frozen.json) from commit
   `1d6d506`, fixed before new scoring. The low, recurrent and atypical
   routes require scores above 1.37, 1.39 and 1.07. Each cutoff
   rounds the largest eligible negative score up to a hundredth and
   adds 0.05. Any event lacking V confirmation at either tolerance
   counts as negative, including unscored events. The policy uses
   an entire recording, including future beats.

Only six, 22 and four calibration patients contributed eligible
negatives to the respective routes. Removing each donor in turn
at fixed limits retained four of eight corrections in every run,
including the low-amplitude case and one p06293 case. No new
unsafe changes occurred in that check. Separately, omitting one
patient at a time from threshold fitting with a fixed archive
produced 11 changes outside the design cases, including two N
and two S. These sensitivities preclude a general safety guarantee.

## Evidence and reproduction

The [matrices](results/lav-results.json), [patient table](results/lav-patients.csv)
and [event ledger](results/lav-events.csv) include both tolerances.
The ledger includes every previous V-to-S error and every switch.
Development scoring checks the S column against the prior matrices.
New signals also undergo full timeline rematching. Missed and unresolved
references remain in recall denominators. Q and unmatched calls outside
annotated intervals are unscored.

[Raw replay](results/lav-replay.json) verified every peak, previous
label, final label and change time on all six changed patients.
The four historical INCART impulse controls retained identical matrices.
All 134 F references remained unresolved (19) or missed (115).
Icentia supplied no F references. F performance remains unverified.

Rebuild the [preceding caches](ventricular_verification.md) first.
The review CSV command takes a physical lead without reference labels.
Use the correct patient identifier for donor exclusion.

```sh
uv run --locked python -m scripts.lav_cache
uv run --locked python -m scripts.lav_bank
uv run --locked python -m scripts.lav_train
uv run --locked --group deep python -m scripts.lav_data
uv run --locked python -m scripts.lav_report
uv run --locked python -m scripts.lav_disagreement
uv run --locked --group deep python -m scripts.lav_replay --development
uv run --locked --group deep python -m scripts.lav_replay
uv run --locked python -m pytest -q tests/test_lav.py
uv run --locked --group deep python -m scripts.lav_review lead.csv --lead ECG --fs 250 --patient icentia-p09998 --output review.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
