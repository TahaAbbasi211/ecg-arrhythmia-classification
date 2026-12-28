# Cross-patient retrieval for residual S beats called V

The experimental automatic rule corrected **four more S beats in SVDB
852**, reducing S called V from 60 to 56. This record influenced rule
design. On the other 18 SVDB test groups and 80 LTSTDB groups the rule
made **no automatic changes**. The most useful transfer result was a
better ranking for review at some budgets. Production decisions and
default CSV output remain unchanged.

## Comparison with the multiscale Transformer

We reused the [preceding multiscale decisions](multiscale_transformer.md),
peaks and exclusions. Of the 60 remaining errors in 852, 53 were among
84 retained V candidates. Seven were outside the candidate grid. Each
new decision can only reclassify a retained V as S. The revised rule
corrected four distinct candidates at both 100 and 150 ms one-to-one
matching tolerances.

| Metric at 100 ms in 852 | Multiscale | With retrieval and guard |
| --- | ---: | ---: |
| S called V | 60 | 56 |
| S precision | 81.93% | 82.21% |
| S recall | 63.55% | 64.80% |
| S F1 | 71.58% | 72.47% |
| V precision | 7.83% | 8.11% |
| Correct V | 9 of 9 | 9 of 9 |

The four changes were at samples 385034, 416368, 466805 and 534870
on the 360 Hz grid. Two came from the repeated-shape route. Across
1,244 windows and 397 groups, all ten changes were true S. One was in
the fitting set, three in calibration, four in 852 and two in Long-Term
AF 100 and 121. We found zero wrong changes, lost V, changes outside
annotation coverage or patient and window regressions at either tolerance.
N and F calls were unchanged. Record 852 has no reference F, so its F
recall is undefined.

## Validation boundaries

* Commit `91ed8e9` fixed the [bank and calibration](results/cpr-frozen.json)
  before scoring 852 and historical test groups. A total of 58 of 95
  fitting groups contributed 9,362 candidates to the bank. A disjoint
  31 of 43 calibration groups supplied 5,677 candidates. Neither set
  contained 852, any of the 18 SVDB test groups or any LTSTDB patient.
* The initial rule corrected two S in 852 and misclassified three N as S.
  We used historical errors including 852 and INCART to revise the rule.
  The four corrections in 852 and the two in Long-Term AF are retrospective.
* Commit `c094609` fixed the [guard](../../src/cpr_guard.py) before scoring
  258 LTSTDB, 16 NSRDB and 100 later European ST-T and long-recording
  windows in this study. These 374 windows contain 1,468 candidates
  including 167 S. The initial rule would have recovered one LTSTDB S.
  The guard blocked it. The guarded rule changed nothing in these windows.
* All 78 SVDB recordings and all 80 LTSTDB groups available here have
  appeared in earlier project research. The LTSTDB signal range request
  for additional data returned HTTP 403. The evidence covers patient
  separation for the new layer. End-to-end performance on previously
  unused patients is still unknown. Patient mappings pool repeated
  recordings where available. Other record IDs are proxies for patients.

## Models and risk controls

Each candidate combines 26 standardized timing and morphology features
with a scaled 128-dimensional frozen ECG embedding. The fitting set
determines feature scaling with equal weight per group. Within each
patient and outcome, the bank stores one mean prototype and up to 12
examples selected by deterministic farthest-first traversal. The three
outcomes are S, V and all other calls including unmatched detections.
The bank has 925 derived example vectors and 118 prototypes.

For each outcome we take the minimum distance per donor, exclude the
query patient's ID and average the three smallest donor distances. We
repeat this calculation with the prototypes. Each set of distances
yields log ratios for S versus V and S versus other. The four margins
and the incoming Transformer log odds feed a patient-weighted logistic
calibrator. The global fit regularizes each source fit for SVDB, MIT-BIH
and Long-Term AF. For an unseen source such as LTSTDB we mix the global
and source coefficients according to the distance between the window's
unlabeled mean evidence and the calibration source means.

The guard requires S support nearby, normalized width at least 0.8,
timing distance below 0.2 and positive S/V retrieval and prototype
margins above 0.05 and 0.10. Ordinary matches also need either timing
support above a score of 0.75 or V separation above 0.80. A separate
route for recurrent shapes requires a score above 0.80, support against
both alternative classes, early timing and closer local S than V.
The low-score route from the first experiment is disabled.

| Rule | 852 correct / wrong | 258 groups outside fitting, calibration and target, correct / wrong | True V lost there |
| --- | ---: | ---: | ---: |
| Joint score above 0.80 alone | 6 / 5 | 34 / 72 | 65 |
| Initial policy | 2 / 3 | 3 / 1 | 0 |
| Guard with global calibration | 1 / 0 | 4 / 2 | 0 |
| Guard with retrieval score | 3 / 0 | 0 / 0 | 0 |
| Guard with prototype score | 4 / 0 | 2 / 0 | 0 |
| Guard with domain-adapted joint score | 4 / 0 | 2 / 0 | 0 |

The score comparisons keep the guard fixed, including both margin
checks. The prototype score matched the full model's automatic counts.
These results do not isolate an incremental automatic benefit from
adding the exemplar scores. The 258-group comparison includes historical
data used for guard revision. Its S called V count fell from 1,035 to
1,033, with 51,045 correct V preserved at 100 ms.

## Generalization and review at a fixed budget

We assessed scores against binary S outcomes at 100 ms and averaged
losses over patients with candidates. Joint calibration **worsened**
SVDB test log loss from 0.332 to 0.528 and Brier score from 0.101 to
0.166. In LTSTDB log loss fell from 0.277 to 0.267 and Brier score
rose from 0.08107 to 0.08123. Across all 65 candidate groups outside
fitting, calibration and target, log loss rose from 0.262 to 0.278.

Commit `fa02742` defined a separate retrospective leave-one-patient-out
experiment. Within each database, a convex mixture of the five scores
was fitted to the other patients' labels with a patient-weighted Brier
loss and a penalty for departing from the incoming score. Every interval
of the outer patient stayed together. The mixture was never used for
the 852 decisions. The automatic transfer cutoff stayed at one in every
fold because the local checks left fewer than five training negatives.

The [fold archive](results/cpr-transfer.json) counts true S among the
top-ranked calls per patient before any new corrections. The table shows
retrieval for possible review. No human confirmed any changes.

| Database | Cap per patient | Calls reviewed in simulation | Incoming | Joint | Retrieval score | Held-out mixture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SVDB | 1 | 12 | 3 | 3 | 3 | 3 |
| SVDB | 5 | 52 | 9 | 10 | 14 | 13 |
| SVDB | 10 | 96 | 15 | 17 | 21 | 21 |
| LTSTDB | 1 | 19 | 3 | 6 | 4 | 5 |
| LTSTDB | 5 | 77 | 20 | 19 | 19 | 20 |
| LTSTDB | 10 | 126 | 26 | 28 | 26 | 26 |

Six groups in each database had at least one candidate S. At ten calls
per patient the SVDB mixture reached all six compared with five for
the incoming score. Five of its six additional hits came from record
892. At one call per patient the LTSTDB joint score reached all six.
LTSTDB group s3077 accounts for 137 of 156 candidate S. The small
number of positive groups and concentration of hits limit inference.
A prospective test should fix one ranking and budget per source before
collecting more patients.

## Reproduction

Use the [multiscale caches](multiscale_transformer.md#reproduction).
Keep raw ECGs, scores and CSVs local. Regenerate in a scratch checkout.
The [record archive](results/cpr-records.json) supports recalculation of
the [group report](results/cpr-summary.json) without the ECG files.

```sh
uv run --locked --group deep python -m scripts.cpr_cache
uv run --locked python -m scripts.cpr_freeze
uv run --locked python -m scripts.cpr_report
uv run --locked python -m scripts.cpr_transfer
uv run --locked python -m pytest -q tests/test_cpr.py
uv run --locked --group deep python -m scripts.cpr_review signal.csv --leads A B --fs 128 --patient svdb-852 --output audit.csv
```

Supply the recording's actual sampling rate, leads and canonical
database-group ID. The optional CSV rejects known fitting and
calibration IDs. It exports the multiscale decision, incoming and
adaptive scores, two S/V margins, joint and retrieval ranks, retrieval
score, route and final decision. Ranks are local to the file. The
transfer study pools windows per patient. Replay of 852 matched all
2,670 peak positions and prior decisions, all 84 joint scores and the
four changed positions in the cached evaluation.
