# Why two recordings dominated deferred S errors

**Keep the existing review queue.** Two of the 715 development patients accounted for 1,102 of the 1,513 false S calls (72.8%) moved to the second tier in the [context experiment](s_context_review.md). All 1,102 matched a reference N at both ±100 and ±150 ms. Four additional deferred calls were unscored. Neither recording contained a reference S.

## Where the errors arose

The [CLD event table](results/cld-events.csv) starts with existing S predictions. CLD can change S to V and changed none in these two recordings. The review queue then assigns priorities without altering any prediction. The errors were already present before those steps.

| Recording | Existing S predictions | Matched N | Unmatched at ±100 ms | Unscored at ±100 ms | Deferred N | Deferred unscored |
|---|---:|---:|---:|---:|---:|---:|
| p03288 | 1,077 | 1,024 | 4 | 49 | 684 | 3 |
| p02862 | 500 | 456 | 1 | 43 | 418 | 1 |

At ±150 ms, one unmatched prediction on p03288 became unscored. All deferred counts stayed the same. The concentration is primarily a classification problem. Extra detections explain none of the 1,102 deferred errors.

## Which conditions moved the N matches?

The [replay](../../scripts/s_context_cases.py) refits the same five rotations, checks the archived rules, cutoffs and metrics, then traces the exact peaks passing each condition. Each column below keeps only the survivors of the previous column. These counts describe the rule in this order and do not estimate independent feature effects.

| Recording | Queued N | Enough neighbors | Early median RR | Variable following RR | Close to control prototypes |
|---|---:|---:|---:|---:|---:|
| p03288, fold 2 | 946 | 946 | 685 | 684 | 684 |
| p02862, fold 4 | 456 | 448 | 424 | 423 | 418 |

Fold 2 required at least six other retained S calls within ±120 seconds and a positive median preceding RR at most 0.70 times the local typical interval. Fold 4 required 12 neighbors and allowed up to 0.75. Both required a median absolute deviation of the following normalized interval of at least 0.05 and a median control distance at most 0.50. After the first two conditions, the last two removed just seven of 1,109 N matches across the pair.

| Group | Calls | Patients | Other S calls within ±120 s | Preceding RR | Following RR | Control distance | Ventricular distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| p03288 deferred N | 684 | 1 | 85 | 0.690 | 1.056 | 0.300 | 0.638 |
| p02862 deferred N | 418 | 1 | 36 | 0.659 | 1.020 | 0.345 | 0.636 |
| Other deferred N | 411 | 7 | 23 | 0.713 | 1.040 | 0.300 | 0.788 |
| Correct S in the original queue | 84 | 19 | 12 | 0.686 | 1.000 | 0.505 | 0.835 |

Values are call-weighted medians. Each group uses reference matches consistent at both tolerances. The short preceding intervals overlap those of correct S calls. [Control prototypes](cycle_length_disentanglement.md) include both N and S. Their distance cannot establish a normal waveform. The archive lacks raw ECG and the full upstream decision trace. It explains the deferral mechanism and cannot establish why the original classifier chose S.

## Does density help a reviewer?

After inspecting development results, we tried prioritizing queued calls with at least 24 other retained S calls within ±120 seconds. We excluded the two cases from comparison budgets and scoring. The original patient rotations remain intact, so those two patients can still contribute to fitting or calibration in other folds. For each fold or historical sample, the comparator takes the same number of lowest review scores in the queue. Ties follow input order. This is exploratory and uses previously studied data.

| Group and ordering | Review slots | False S | True S | Unscored | Patients with flagged errors |
|---|---:|---:|---:|---:|---:|
| Other 713 development patients, density | 1,189 | 1,097 | 0 | 92 | 12 |
| Other 713 development patients, score | 1,189 | 1,089 | 2 | 98 | 35 |
| Historical 36, density | 58 | 57 | 1 | 0 | 1 |
| Historical 36, score | 58 | 56 | 1 | 1 | 4 |
| Historical 24, either | 0 | 0 | 0 | 0 | 0 |

Both tolerances give the same comparison. The eight extra errors on development came with substantially fewer patients represented. In the first historical sample, all 57 errors selected by density belonged to one patient. The second sample had no qualifying calls despite 54 errors in the queue. Outside the queue, the same density threshold also matched 61 correct S on the other development patients and 247 on the first historical sample. Density alone would be unsafe grounds for automatic suppression.

The [pre-QRS follow-up](s_pre_qrs.md) compares archived patient summaries and identifies the peaks for a raw waveform comparison with correct S calls in dense recordings. No protected evaluation patients, new signals, application code or production assets were used here.

## Reproduction

Run from the repository root with the locked development dependencies. The [results](results/s-context-cases.json) include both tolerances and source hashes.

```sh
uv run --locked python -m scripts.s_context_cases
uv run --locked python -m pytest -q tests/test_s_context_cases.py
```

Data credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/), [DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952). Icentia derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Research only.
