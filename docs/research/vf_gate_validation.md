# Does the parent F score threshold help?

**Retain the 0.10 floor in the research mixture.** In a patient-separated check, removing the floor added 13 V-as-F errors and recovered no F beats. All 13 errors came from one patient. Earlier replay results favored removing the floor but were also concentrated in individual patients. Evidence for a general advantage in either direction is limited.

## Patient separation

The [previous mixture](vf_moe.md) reused the gate training patients to describe development performance. This [follow-up](../../scripts/vfm_validate.py) separates patients used for the base models, patients used to fit the gate, and the patient being evaluated. It reuses the four archived folds from DS1 and INCART. For each evaluation patient, the base models were trained on the other three folds. Only other patients in that patient's held-out fold may supply labeled disagreements for the new gate. This prevents training the gate on scores from base models that had seen the evaluation patient.

Keep the six features, bootstrap scheme, upper-quartile decision and cutoff of 0.45 fixed. Compare the original parent F score minimum of 0.10 with zero using the same fitted gate. The development recordings are 257 or 360 Hz, so the low-rate override is inactive. If the remaining disagreements have fewer than two training patients or only one winning expert, use the original Transformer for both alternatives. With no disagreements the common decision suffices. Patients with no eligible calls retain all parent labels. This check isolates fitting. Earlier parameter choices used these data, so it cannot substitute for evaluation on new subjects.

## Development results

[Individual results](results/vfm-floor-study.json) cover 54 development patients. Seventeen received separate gate fits. Four required the Transformer fallback, 29 had no disagreements and four had no eligible calls. Out of 88 disagreements with a matched V or F reference, 59 could be scored by a separately fitted gate. Another 29 used the fallback. The full counts below include all development patients and missed beats. The last column isolates the same 59 disputed beats for each method.

| Method | V labeled F | F labeled V | Combined | F F1 | Errors in 59 disputes |
|---|---:|---:|---:|---:|---:|
| Five-class | 202 | 287 | 489 | 14.59% | 32 |
| Transformer | 139 | 283 | 422 | 16.61% | 20 |
| Contrastive | 154 | 287 | 441 | 15.73% | 32 |
| Gate with floor | 139 | 288 | 427 | 15.69% | 24 |
| Gate without floor | 152 | 288 | 440 | 15.43% | 37 |

The 16 added F labels were 13 true V beats from MIT-BIH 223 and three true N beats already classified as V. The pair endpoint counts only the former. All N, S and X predictions were preserved in both alternatives, so N and S precision, recall and F1 remained fixed. Excluding 223 eliminates the difference in pair errors. The previous 416-error development figure described a gate fitted to all disagreements. The 427-error result includes smaller patient-separated fits and the fallback cases.

## Retrospective sensitivity

Each archived cohort has a single native sampling rate. With the 128 Hz guard retained, removing the floor changes only strict DS2 and European ST-T. Reconstruct this comparison from the original frozen matrices, using the no-floor control above the guard boundary and the guarded mixture below it. The comparison was motivated by the previous replay, so these results are exploratory.

| Cohort | With floor | Without floor | Change excluding the largest contributor |
|---|---:|---:|---:|
| Strict DS2 | 70 | 66 | +1 without 213 |
| European ST-T | 169 | 145 | +5 without e0605 |
| SVDB | 28 | 28 | Unchanged |
| Long-term ECG | 1,633 | 1,633 | Unchanged |
| Long Term AF | 51 | 51 | Unchanged |

On strict DS2 the rule without the floor added 13 F predictions, of which five were correct. On European ST-T it added 181 F predictions, of which 30 were correct. The remaining 151 included 142 N, one S, six V and two unmatched events. This illustrates why pair errors and F precision must be assessed together. The original model and its operating point remain unchanged.

## Reproduction

Use the out-of-fold arrays and archived JSON from the [mixture study](vf_moe.md#reproduction). PyTorch is unnecessary for this check. The script refits the gate from patient-separated inputs and does not change the frozen weights.

```sh
uv run --locked python -m scripts.vfm_validate
uv run --locked python -m pytest -q tests/test_vfm.py
```
