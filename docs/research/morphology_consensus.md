# Adaptive candidate gates and morphology consensus

The [previous study](adaptive_retrieval_fusion.md) reported seven
ventricular beats called S on p09482. The new stage corrected **all
seven** at both ±100 and ±150 ms. This patient informed the design
and is now a development case. It was excluded from the donor bank,
classifier fit and risk calibration.

## What changed on p09482

The eight residual S calls formed one tightly timed group. For each
query, the other seven beats provided a template. The original
requirement for the smoothed fraction of timing-compatible V proposals
was above 0.35. The observed range was 0.175–0.184. With consistent
templates, the required fraction fell to about 0.13–0.14. Seven beats
passed both the upstream V shape check and the amplitude decision.
The remaining unscored call had V similarity of 0.947, below the fixed
0.95 gate, and remained S.

V recall improved from 0/15 to 7/15 (46.67%). Five other V remained
unresolved and three were missed. The sole reference S remained
unresolved. After correction there were no scored S predictions, so
S precision on this record is undefined. No new peaks were inserted.

## Decision procedure

1. On a single recording, start from the previous classifier's remaining
   S calls. Restrict peer selection to usable, premature complexes with
   a following pause. Compare relative amplitude and both adjacent RR
   intervals. Exclude the query from its own template. Require cosine
   similarity above 0.90 on the normalized, polarity-aligned QRS bins.
2. Fit a median template, trim outliers and refit the center. Require
   at least two other members spanning more than 30 seconds, coverage
   above 60% of the compatible peers, query similarity above 0.94 and
   median member similarity above 0.96. Retain the fixed signal-quality,
   timing, amplitude-dispersion and V similarity checks.
3. Scale the support threshold by cluster size, coverage, shape agreement
   and amplitude dispersion. The threshold is `0.35 − 0.23 × strength`.
   It never falls below 0.12. This relaxation changes only the candidate
   gate. Both final decision limits stay fixed.
4. The amplitude route scores the local median, query amplitude and
   robust deviation, penalizing irregular timing. The learned route
   requires three peers and a difference from the normal template.
   Its logistic model combines 16 features including morphology,
   agreement, timing, cross-patient evidence and S call count. Each
   class receives the same total fit weight, split equally between its
   contributing patients and then between their examples. The score has no probability calibration.
5. The amplitude limit of 1.74 covers all eligible development
   negatives before the fraction gate. The learned limit of 0.58
   uses the worse negative score from the full model and a final-stage
   refit excluding the query patient. Both round the maximum up to a
   hundredth and add 0.10. Anything lacking V confirmation at both
   tolerances counts as negative, including unscored events.

[Commit 9911024](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/9911024)
froze the [model and limits](results/mcg-frozen.json) before independent
scoring. Among 35 training patients, only five supplied the nine
confirmed V examples. The other 334 examples were negative controls.
The amplitude and learned routes had 33 and nine patients contributing
negatives, respectively. These small counts limit generalization.

## Development results

The earlier 487 development and 14 evaluation patients form the new
501-patient development cohort. Of 12,955 residual S calls in 307
patients, 12 were corrected across p09482 (seven), p05428 (four)
and p04727 (one). All 12 matched V at both tolerances. No N, S,
F or unscored prediction was switched. A sensitivity check omitted
one patient at a time from the final classifier fit and from the list
of risk control scores. All five non-target corrections remained and
no unsafe change was observed. Upstream models stayed fixed and the
control scores for other patients were reused. This check uses development data only.


At ±100 ms, running only the amplitude route corrected seven beats,
and running only the learned route corrected five. Keeping the original
0.35 support threshold corrected five and left p09482 unchanged.
Requiring an additional 0.10 margin on both final score cutoffs
retained all 12 corrections.

[Removing each peer in turn](results/mcg-stress.json) retained every
correction on p09482 in all seven trials per beat. With upstream
features fixed, retention was 16/19 on p04727 and 13/24 across the four
beats on p05428. No new changes appeared. Dependence on a small
number of peers remains a concern, especially on p05428.

| Development metric at ±100 ms | Previous | Adaptive |
| --- | ---: | ---: |
| V called S | 110 | 98 |
| Patients with at least one correctly classified V | 170 | 172 |
| S precision | 10,050/11,387 (88.26%) | 10,050/11,375 (88.35%) |
| S recall | 10,050/43,571 | 10,050/43,571 |
| N recall | 220,622/1,900,369 | 220,622/1,900,369 |
| V recall | 6,736/53,642 (12.56%) | 6,748/53,642 (12.58%) |
| V precision | 6,736/6,944 | 6,748/6,956 |

After removing p09482, the 95% paired patient bootstrap intervals for
the gains in S precision and V recall both include zero (10,000 draws,
seed 42). Of the 98 remaining V-to-S errors, 39 were in p04608.

## Independent evaluation

The [screen](../../configs/mcg.json) excluded previously screened
patients and duplicate waveform hashes. It used the prior annotation-based
enrichment rule on Icentia s00 records. Among 64 mixed, 72 ventricular
and 24 S controls, three, 15 and four respectively met the original
criterion of fewer than ten detected peaks per minute. All 22 were
evaluated. Results apply only to this selected subset.

Seven patients had 50 S calls, including nine unscored calls. None
passed the new gates. All per-patient confusion matrices were unchanged
at both tolerances. At ±100 ms, S precision was 31/41 (75.61%), S recall
31/89, N recall 19,800/73,525, and V recall 169/778 (21.72%) with
at least one correct V in 11 patients. **Independent coverage did
not increase.** One correctable V-to-S error gives little evidence
about sensitivity to this error type.

The only such error was at sample 575720 (360 Hz) in p06042.
The support fraction was already high (0.938), but V similarity
was 0.748, upstream consensus was 0.803 and there was no qualifying
peer group. Relaxing the support fraction alone cannot address it.
No thresholds were changed after evaluation. A follow-up should
test an independent source of morphology evidence for isolated
beats and evaluate on additional patients with confirmed V-to-S errors.

## Audit and reproduction

The [full comparison](results/mcg-results.json), [patient table](results/mcg-patients.csv)
and [event ledger](results/mcg-events.csv) cover one-to-one reference
matching at ±100 and ±150 ms. The ledger contains every previous
V-to-S error and all changes. The previous S column was verified
against the aligned labels. New timelines also underwent full
rematching. Missed and unresolved beats count in recall denominators.
Q and unmatched calls outside annotated intervals are unscored.

[Raw replay](results/mcg-replay.json) checks the peak sequence, both
label sequences and the times of changes on affected recordings.
The four historical INCART impulse controls retained identical
matrices. Their 134 F references included 19 unresolved and 115
missed beats with zero correct F. Icentia supplied no F annotations.
F performance remains unverified.

Rebuild [previous caches](adaptive_retrieval_fusion.md) first.
The offline review command uses one physical lead and its patient
identifier for upstream donor exclusion. It uses future beats and
does not consume reference labels. The deployed model and mobile
assets remain unchanged.

```sh
uv run --locked python -m scripts.mcg_cache
uv run --locked python -m scripts.mcg_train
uv run --locked --group deep python -m scripts.mcg_data
uv run --locked python -m scripts.mcg_report
uv run --locked --group deep python -m scripts.mcg_replay --development
uv run --locked --group deep python -m scripts.mcg_replay
uv run --locked python -m scripts.mcg_stress
uv run --locked python -m pytest -q tests/test_mcg.py
uv run --locked --group deep python -m scripts.mcg_review lead.csv --lead ECG --fs 250 --patient icentia-p09482 --output review.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
