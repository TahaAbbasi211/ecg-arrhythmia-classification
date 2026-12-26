# Two-lead fusion for F recovery

Offline research only. Keep the previous combined F recovery as comparator, including referrals.
Only previously normal calls may become F. Protect every S and V prediction and require zero
new errors on correct N calls. Success requires additional true F on new patients, no decline
in N, S or V precision, recall or F1, and gains beyond a single patient. Assess each database separately.

## Protocol before external replay

Use the out-of-fold MIT-BIH DS1 and INCART predictions to choose the rule. Maximize the number
of beneficiaries among operating points with only correct changes. Break ties by gains outside the
largest contributor, total gains, lower required V density, then lexicographic threshold order.
Limit automatic interventions to the three highest qualifying scores per recording or block.
Report uncapped, individual seed, no-density, no-attention, mono and loose controls.
The separate top-three ranking is a hypothetical review workload and never changes labels.

Use the first ten minutes of all LTSTDB and audited SDDB records. Group LTST records by
patient prefix and use SDDB records as units. Exclude windows with no mapped beat annotations.
A rejected primary signal counts all annotated beats as missed for both models. A rejected
second lead preserves the previous decisions. Also report a separate challenge set selected by
the greatest F count among later complete aligned ten-minute blocks with F per record (earliest tie).
The inventories and signal quality were inspected before scoring. The two arms share patients.
Do not pool them or use challenge precision as a population estimate.
Replay MIT-BIH strict DS2 separately as a previously examined benchmark. No test threshold search.
Use the paired patient bootstrap with the existing seed and report valid replicates.

## Implementation

[LTSTDB](https://physionet.org/content/ltstdb/1.0.0/) and [SDDB](https://physionet.org/content/sddb/1.0.0/)
were new evaluation sources for this project. The split uses the LTSTDB record prefix for 80 patients across
86 recordings, and the 12 SDDB recordings with reviewed `.atr` files. We did not use SDDB `.ari` annotations.
Across independent public databases there is no shared identifier to rule out duplicate people. The result
describes previously unused datasets and their documented patient groups. We inventoried reference F counts
before prediction. These are retrospective research samples. No clinical validation is implied.

* Build both 200-sample windows at the primary detector's 360 Hz indices. Use MLII and the other channel
  in MIT-BIH, II and V1 in INCART and the first two channels in each external source. All 237,235 primary
  development windows matched the previous cache exactly. Reference peaks never locate model inputs.
* Encode eight 12-sample QRS patches per lead together with residuals from each recording median.
  Exchange keys and values across the two leads with bidirectional scaled dot-product attention.
  Combine the mean and maximum pooled embeddings with primary timing and both morphology feature sets.
  Whole-block normalization requires offline processing.
* Each 18,229-parameter model predicts N, S, V, F and unmatched detections. Q is excluded from fitting and
  participates in alignment only. Use inverse square root patient frequency within class, class costs
  2 for N and 3 for F, and mine difficult N examples from training patients only. Four disjoint folds
  and a full refit per configuration give 20 fits. The two attention seeds were 42 and 73.
* [The frozen rule](results/mlf-frozen.json) requires both uncalibrated cross-lead scores at least 0.975,
  the pooled two-lead score at least 0.90, primary template distance at least 0.10 and at least 10% prior V.
  Reject flat or duplicated auxiliary windows. Missing auxiliary leads and rates below 180 Hz preserve
  prior labels. Low-rate benchmarks were not re-evaluated. Every prediction uses the preceding
  [combined strategy](f_recall.md#exploratory-support-gate) as the common starting point.
* The pooled control uses both leads without exchange. The mono control repeats the primary input
  and its features. All controls share the quality mask and operating cutoffs. Comparisons at fixed
  cutoffs include calibration differences. The main rule also uses an ensemble.

## Development and dependence on individual patients

Average precision for F among the original five-class model's N calls was
[0.170](results/mlf-cross.json) and [0.426](results/mlf-replicate.json) for the attention seeds,
[0.192](results/mlf-pooled.json) for pooled and [0.088](results/mlf-mono.json) for mono.
The large variation between seeds precludes attributing a reliable gain to attention.

[Development](results/mlf-development.json) gave 22 pure settings among 240. The selected rule raised
F recall from 85/634 (13.41%) to 90/634 (14.20%), with no lost N. Patient-mean F recall across the
24 F-positive patients rose by 0.36 percentage points. The paired 95% bootstrap interval for the
pooled recall change was 0.00 to +2.21 percentage points. This descriptive interval omits selection
uncertainty. Two extra F came from MIT-BIH 208 and three from two INCART patients. Using only the
two attention models gave identical changes. The loose 0.90 cutoff gained 65 F and lost 52 correct N.

MIT-BIH 208 contributed 373 of 634 reference F. Excluding this patient from scoring left a gain
from 72/261 to 75/261. [Removing 208 from fitting the new models](results/mlf-sensitivity.json)
eliminated that gain. We retrained all four models on the three affected folds, reusing only the
already disjoint fourth fold. [Equal F sampling mass per patient](results/mlf-equal.json) in another
12 fits without 208 gained zero F and lost one correct N. These sensitivity checks hold the older parent
models and operating point fixed. They isolate dependence in the new stage and do not retrain the
entire pipeline.

## External replay

Commit `6e240a3` fixed the primary analysis before external scoring. After seeing the first two arms,
we evaluated all other complete aligned ten-minute windows containing F as a supplemental challenge.
These later windows overlap in patient identity with the earlier samples. We kept both the thresholds
and comparator fixed. Rows below must be interpreted separately. The denominator includes missed detections
and unresolved reviews. Counts are true F calls divided by all reference F.

| Source and sampling | Units with F / total | Prior | Fusion | Correct N lost |
|---|---:|---:|---:|---:|
| [LTSTDB first](results/mlf-ltstdb.json) | 4 / 80 | 0/5 | 0/5 | 0 |
| [SDDB first](results/mlf-sddb.json) | 1 / 10 | 0/1 | 0/1 | 0 |
| LTSTDB enriched | 32 / 32 | 24/71 | 24/71 | 0 |
| SDDB enriched | 11 / 11 | 10/50 | 10/50 | 0 |
| [LTSTDB remaining](results/mlf-more-ltstdb.json) | 19 / 19 | 251/521 | 251/521 | 0 |
| [SDDB remaining](results/mlf-more-sddb.json) | 9 / 9 | 51/258 | 51/258 | 0 |
| [MIT-BIH strict DS2, previously inspected](results/mlf-mitdb.json) | 6 / 21 | 160/387 | 160/387 | 0 |

SDDB records 36 and 51 had no mapped beat labels in the first block. The auxiliary gap in 35
preserved prior decisions. A primary gap in the enriched block of 45 and another in a later block
of 52 counted as misses. The 21 strict DS2 comparator matrices matched the previous replay exactly.
Record 202 was excluded due to patient overlap with training.

The primary rule made no changes in any external arm. N, S and V precision, recall and F1
remained identical. The paired F recall differences were zero in every valid resample.
Only 1,970/2,000 LTSTDB and 1,271/2,000 SDDB first-block resamples had an F reference.
With just six such beats across both first-block samples, identical decisions give no evidence
of equivalence or improved generalization.

### Exploratory findings

One predeclared control, the single cross-lead model with seed 42, had two additional true
positives and zero lost N across the external replays. We singled it out after examining results.

| Arm | Prior F recall | Seed 42 | Paired 95% interval for change in percentage points | Contributor |
|---|---:|---:|---:|---|
| SDDB enriched | 10/50 (20%) | 11/50 (22%) | 0 to +6.45 | 49 |
| LTSTDB remaining | 251/521 (48.18%) | 252/521 (48.37%) | 0 to +0.25 | s2010 |

Neither gain survives removal of its contributing patient. The LTSTDB contributor had 368 of
521 reference F. There was no gain on either first-block arm, the other two challenge arms or DS2.
The other seed lost correct N calls. In the 208 exclusion refit, seed 42 also lost seven correct
N calls in development. Keep this option exploratory.

The ranking-only control put 10 additional F among 102 flags for 9 patients in enriched LTSTDB,
and 103 among 627 flags for 15 patients in the remaining LTSTDB blocks. In the latter group
503 flags were correct N. Reviewing these candidates would require substantial manual work.
The stored hypothetical switches quantify that workload. They are excluded from reported automatic recall.
Removing the V density floor recovered two F in enriched LTSTDB but lost a correct N on the first
blocks and six more in the later blocks.

**Decision.** Keep the previous classifier unchanged. The next experiment should use more independent
F-positive training patients and reserve an untouched patient-level confirmation set before selecting
a new rule. The current ranking may help prioritize annotation, subject to independent review.

## Reproduction

Use Python 3.12 with the [existing F recovery inputs and checkpoints](f_recall.md#reproduction).
These runs used CPU PyTorch 2.15.0. Use a separate checkout for regenerating frozen artifacts.
The first command audits committed reports without downloading signals or installing PyTorch.

```sh
uv run --locked python -m scripts.mlf_report
uv run --locked python -m scripts.mlf_prepare
uv run --locked python -m scripts.mlf_external
uv run --locked --group deep python -m scripts.mlf_train cross replicate pooled mono
uv run --locked --group deep python -m scripts.mlf_freeze
uv run --locked --group deep python -m scripts.mlf_evaluate mitdb ltstdb sddb
uv run --locked python -m scripts.mlf_remaining
uv run --locked --group deep python -m scripts.mlf_evaluate --remaining ltstdb sddb
uv run --locked --group deep python -m scripts.mlf_sensitivity
uv run --locked --group deep python -m scripts.mlf_sensitivity --equal-f
uv run --locked python -m scripts.mlf_report
```

The acquisition tools use PhysioNet version 1.0.0, request only the required WFDB signal byte
ranges and verify the stored hashes. Header and annotation hashes come from the source manifests.
Block digests pin the first download and do not authenticate the complete signal file.
The cache lives in the system temporary directory under `biovanta-mlf`. Local weights live in
`runs/`. Neither is committed.

For synchronized CSV channels in mV, supply the true rate, two different column names and a new output path.

```sh
uv run --locked --group deep python -m scripts.vft_review input.csv --column MLII --second-column V1 --fs 360 --output review.csv
```

The three new columns give the primary research label, lower cross-lead score on eligible N calls and exploratory seed 42 label.
An empty score means that no two-lead score was available. The tool assumes aligned acquisition
and does not detect clock offsets. The portable comparison agreed on all 3,248 labels and 2,814
eligible scores for MIT-BIH 213. For the enriched block of SDDB 49, all 706 labels and 616 scores matched, including the seed 42 change.
