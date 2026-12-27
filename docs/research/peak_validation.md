# Two-lead validation of suspected ventricular peaks

**Decision.** Keep the adaptive rule in offline research. It removed
5,352 unmatched V calls from the first 28 Long Term AF prefixes and
5,963 from a separate 28-record replication. No additional reference
beat was missed in the primary replay. Almost all the reduction came
from periods without nearby reference beats. The results support an
artifact check on these files. They do not establish better classification
during continuously annotated AF. The app, deployment assets and
reviewer queues remain unchanged.

## Results on the frozen research comparator

False V includes unmatched detections and calls on other eligible
reference classes. Unmatched V is a subset. Arrows compare the original
output with the primary adaptive mask. The source is the
[PhysioNet Long Term AF Database v1.0.0](https://physionet.org/content/ltafdb/1.0.0/).
The existing [two-queue study](safe_improvement.md) had identified
5,894 unmatched V in the first evaluation block.

| Block | Records | False V | Unmatched V | V precision (%) | V recall (%) | V F1 (%) |
|---|---:|---:|---:|---:|---:|---:|
| Development, first 30 min | 16 | 5,220 → 984 | 4,372 → 136 | 15.48 → 49.28 | 92.91 | 26.54 → 64.40 |
| Evaluation, first 30 min | 28 | 6,895 → 1,543 | 5,894 → 542 | 5.57 → 20.87 | 61.95 | 10.23 → 31.22 |
| Same records, minutes 30–60 | 28 | 533 → 533 | 168 → 168 | 49.33 | 66.97 | 56.81 |
| Replication, first hour | 28 | 13,043 → 7,080 | 9,193 → 3,230 | 5.29 → 9.32 | 78.20 | 9.90 → 16.66 |
| MIT-BIH strict DS2 | 21 | 168 → 168 | 15 → 15 | 94.86 | 96.78 | 95.81 |
| SVDB | 78 | 1,505 → 1,505 | 35 → 35 | 84.37 | 81.71 | 83.02 |

The primary rule reduced false V by **77.62%** on the first evaluation
block and **45.72%** on replication. The respective paired record
bootstrap intervals were 50.03–92.99% and 19.50–76.39% (10,000 resamples,
95% percentile limits, seed 42). Fourteen and eleven records benefited.
Repetitions of the same patients were kept separate. The 16 development
records, 28 evaluation records and 28 replication records have distinct
LTAFDB identifiers. The replication identifiers came from two earlier
temporal experiments. Their histories and the first evaluation block
were previously examined in this project. The split is specific to this
study. Unique people across different databases cannot be verified.

Every primary exclusion was unmatched. Comparing complete matrices
for each record showed unchanged N, S and F calls, true positives, missed
references and V recall. The AF blocks contain no reference F, so they
cannot establish F recall preservation. The two controls include 387
MIT-BIH and 23 SVDB reference F. F detections remained 108 and zero
respectively. These results leave the existing SVDB F deficit in place.

## Why the time window matters

Some AF files have long unannotated lead-ins with abrupt alternating
plateaus about half a second apart. Both leads can trigger on these
edges. A detection without a matching annotation cannot by itself
establish a physiologic false positive. We assessed three views of the
same outputs. Boundaries and reference distances enter evaluation only.

| AF block | Entire recording | First through last reference | Within 2 s of a reference |
|---|---:|---:|---:|
| Development | 5,220 → 984 | 890 → 890 | 919 → 919 |
| Evaluation | 6,895 → 1,543 | 2,148 → 1,399 | 1,432 → 1,432 |
| Following half-hour | 533 → 533 | 533 → 533 | 529 → 529 |
| Replication | 13,043 → 7,080 | 6,936 → 6,936 | 6,975 → 6,973 |

Entries are false V counts. The middle view includes 100 ms of
matching tolerance at each end. All 749 removals within that span
in the evaluation cohort came from record 74, inside a gap of about
515 seconds between annotations. The additional two-second view
was introduced after observing this gap. It retains all matched
detections and can include unmatched events just outside the span.
No reference is dropped in any view.

## Detection and signal quality

Commit `e7a59f5` froze the rule after inspection of the 16 development
prefixes. The offline implementation runs the existing detector
independently on both synchronized leads at 360 Hz. The primary lead
defines the original classifiable centers. The second lead provides
corroboration within 10% of the local median RR, clipped to 18–32
samples. There is no insertion of secondary-only peaks.

For each lead, compare local QRS-band energy with the adjacent background
and penalize high second-difference roughness. Use a 31-candidate
median to measure sustained quality. Separately compute the strongest
absolute normalized correlation with a 1 Hz square over four seconds
of the resampled signal, allowing every phase and either polarity.
The primary rule requires both fits above 0.48. Their geometric mean
must exceed 0.78 adjusted by the following evidence.

- Add 0.04 when a matching secondary peak has a quality score of at least 0.35.
- Subtract 0.07 when the local median RR is within nine samples of 180.
- Subtract 0.09 for a median joint fit of at least 0.75 over seven candidates.

Only original V calls more than 72 samples from either neighbour
can be excluded. The decision comes after classification and leaves
the original RR features intact. No surviving beat is relabeled.
This centered analysis uses future samples and is unsuitable for
streaming without a separately tested adaptation. For each mask we
repeat one-to-one matching at 36 samples and assert that every
remaining reference assignment is identical. Removed reference beats
would remain as misses. Q participates in matching and is excluded
from class metrics.

### Comparisons and exploratory checks

A disagreement-only filter with a secondary quality floor lost 20
correct V in the first AF evaluation block, 29 in the following block,
79 in MIT-BIH and 215 in SVDB. The single-lead pulse check removed a
matched N reference on the evaluation block. The fixed two-lead rule
removed 5,346 unmatched V there. The adaptive rule removed six more.
The archive also reports a transient check and a version operating
on all classes.

After observing the limited effect near references we fitted a
supplemental 60-tree logistic gradient boosting model on 34,996
development detections within two seconds of a reference. There were
1,314 unmatched examples. Use inverse record size weights and eightfold
weight for unmatched detections. In four record-held-out folds, set
the threshold to the larger of 0.90 and the highest score on eligible
matched V proposals plus 0.02. The result was 0.90 with only 21
eligible matched controls. Model `d20527b` was committed before
scoring replication. The learned check missed two true V on SVDB
and removed other matched beats. We rejected this operating point.

An exploratory restriction requires at least five additional proposals
in a centered ten-second window. It retained every matched beat in
this replay. All 2,609 additional exclusions came from replication
record 114. False V near references fell from 6,975 to 4,364 including
the primary rule, with a record bootstrap interval of 0–68.24% for
relative reduction. This restriction was designed after examining
the failures. It needs independent confirmation. The CSV audit can
flag these cases separately.

## Reproduction and audit

[Protocol](results/pv-frozen.json) · [Results](results/pv-summary.json)
· [Per-record matrices](results/pv-records.json) · [Noise model](results/pv-risk.json)
· [Follow-up checksums](../../configs/pv-followup.json)
· [Replication checksums](../../configs/pv-replication.json)

The tests use archived counts and synthetic inputs. Full regeneration
requires the existing [research caches](group_safety.md#audit-and-reproduction),
including the original MIT-BIH, SVDB and residual AF timelines under
`runs/mt`. Use a separate checkout to regenerate results. The following
commands recreate local AF prefixes, features and reports.

```sh
uv run --locked python -m scripts.rs_fetch
uv run --locked python -m scripts.sp_fetch
uv run --locked --group deep python -m scripts.pv_base
uv run --locked python -m scripts.pv_cache
uv run --locked python -m scripts.pv_fetch
uv run --locked --group deep python -m scripts.pv_followup
uv run --locked --group deep python -m scripts.pv_replication
uv run --locked python -m scripts.pv_report
uv run --locked python -m pytest -q tests/test_peak_validation.py
```

The optional `scripts.pv_freeze` and `scripts.pv_risk` commands rebuild
the frozen rule metadata and supplemental model from development
features. Numerical and dependency differences can change hashes.
Raw recordings and feature caches stay local.

For an offline CSV in mV supply synchronized columns in primary and
secondary order. Choose a new output file.

```sh
uv run --locked --group deep python -m scripts.pv_review signal.csv --leads ECG1 ECG2 --fs 128 --output audit.csv --burst-audit
```

The audit keeps each original 360 Hz index, source decision, keep flag,
validated decision, nearest secondary distance in samples, agreement,
quality and square fits. A zero keep flag corresponds to EXCLUDED.
The optional burst flag leaves the primary decision unchanged. Local
CSV replays matched all 2,877 detections in record 74 and 8,128 in 114.
No validation results are used by the deployed classifier.
