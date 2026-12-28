# Cross-dataset graph learning and local prototype refinement

The optional domain audit corrected **8 of 72 remaining S beats called
V in SVDB 852**. All nine true V beats retained their correct calls.
Of 119 remaining V calls, 64 are S and 46 are N. The low V precision
remains a limitation. Record 852 informed the decision rules and was
excluded from weight fitting.

The historical SVDB test replay helped **2 of 18** groups and the LTSTDB
replay helped **3 of 80**. Both groups had one beneficiary in the
[previous attention audit](percentile_gat.md). The new beneficiaries are
880 in SVDB and s20501 and s20651 in LTSTDB. We used historical errors to
revise the decision rules. The third LTSTDB interval from each recording
produced **zero changes**. The increase in coverage on replay still needs
confirmation in untouched patients. The production classifier and default
CSV remain unchanged.

## Paired results

We reused the preceding peak grid, exclusions and attention decisions.
Only retained V calls can change to S. The table uses one-to-one matching
within 100 ms including missed references and extra detections. Matching
within 150 ms produced the same changes. A group benefits when the new
layer recovers at least one S. Records stand in for patients where subject
mappings are unavailable. We pool repeats within each database.

| Evaluation | Groups | With candidates | Helped | S called V before | After | Correct V retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weight fitting | 95 | 58 | 4 | 1,265 | 1,244 | 13,680 |
| Calibration | 43 | 31 | 0 | 472 | 472 | 9,300 |
| Target 852 | 1 | 1 | 1 | 72 | 64 | 9 |
| Historical test | 143 | 31 | 2 | 679 | 676 | 24,838 |
| Additional LTDB and Long-Term AF | 19 | 15 | 2 | 163 | 161 | 24,109 |
| NSRDB | 16 | 0 | 0 | 1 | 1 | 0 |
| First LTSTDB intervals | 80 | 15 | 2 | 47 | 45 | 699 |
| Second LTSTDB intervals | Same 80 | 9 | 2 | 127 | 112 | 611 |
| Third LTSTDB intervals | Same 80 | 9 | 0 | 43 | 43 | 788 |
| All 1,144 windows | 397 | 155 | 12 | 2,869 | 2,818 | 74,034 |

Across 28,084 candidates the final replay made 51 correct changes,
including development. There were no incorrect changes. N and F counts
and V recall were unchanged in every window. Record 852 contains no F
references. Of the 72 residual errors there, 65 reached the graph.

| Measure | 852 before | 852 after | SVDB test before | SVDB test after |
| --- | ---: | ---: | ---: | ---: |
| S precision | 81.013% | 81.633% | 63.178% | 63.248% |
| S recall | 59.813% | 62.305% | 44.898% | 45.034% |
| S F1 | 68.817% | 70.671% | 52.492% | 52.609% |
| V precision | 7.087% | 7.563% | 93.542% | 93.657% |
| V recall | 100% | 100% | 81.041% | 81.041% |

The three SVDB test recoveries came from 880 (one) and 892 (two).
Across all 78 SVDB groups the count fell from 987 to 958. Across 258
LTSTDB windows it fell from 217 to 200. One LTSTDB recording, s30771,
accounted for 15 of those 17 recoveries. S recall across LTSTDB rose
from 37.404% to 37.586%. Results remain concentrated in few people.

## Learning patient and domain structure

For each candidate, neighboring predictions from the preceding audit
supply N, S and V anchors within 300 retained beats on either side.
The query cannot contribute to its own template. For each class we rank
neighbors using two-lead QRS cosine distance, pre-QRS distance and the
absolute differences of normalized preceding and following RR intervals.
The respective weights are 1, 0.12 and 0.8. The closest 16 initialize
a weighted template. Two refinement passes reduce the contributions of
outliers relative to the current centroid. An absent class has zero mass
and distance fields set to two. This fallback can satisfy a distance
check in sparse windows, so the distance alone does not establish support.

Each of the 25 positions in the directed two-hop graph receives the
query's 18 prototype features alongside the 44 prior node features.
Two attention layers map these inputs to 20 and 12 channels. The model
predicts S, V or other. This offline analysis uses future beats.

The fitting set includes 9,396 candidates from 58 groups across Long-Term
AF, SVDB and MIT-BIH. Sampling balances patients within each outcome.
Each training step takes 112 queries, then samples same-outcome partners
from different databases where available. We penalize squared differences
between mean embeddings for each outcome and source against their paired
counterparts. A second penalty encourages matching class probabilities
on cross-database pairs. Coefficients are 0.6 and 0.8. The objective
encourages invariance without establishing it. The model receives no
patient ID, domain ID or reference label at inference.

Each variant trains three seeds for 400 AdamW updates with learning rate
0.003, weight decay 0.025, graph-wide feature dropout 0.12 and label
smoothing 0.02. NumPy export was checked against PyTorch. All three
seeds must favor S over the combined alternatives. The [eligibility
checks](../../src/domain_guard.py) use width and timing percentiles,
support in the local rhythm and prototype distances.

## Evaluation sequence and limits

1. Commit `e84f545` fixed the four ensembles and initial rule after
   development. The initial evaluation lost six V beats across SVDB and
   Long-Term AF. These outcomes informed additional safeguards.
2. Commit `359e980` added a width and recurrence check and alternative
   routes for narrow beats, low V burden and recurring S morphology.
   We then evaluated one additional ten-minute block from each of the
   86 [Long-Term ST Database](https://physionet.org/content/ltstdb/1.0.0/)
   recordings. We excluded all earlier sampled blocks and chose the
   remaining complete block with the most S references, breaking ties by
   V count then earliest start. The [manifest](../../configs/dig-ltstdb.json)
   records offsets and checksums. This S-enriched temporal replication
   included 77 candidates with 34 true S. Neither of the two eligible S
   passed the model threshold. The 80 patients were already represented.
3. We retrained the final graph layer in three folds of 26 SVDB records.
   Each fold excludes its test IDs from the original fitting pool. Earlier
   pipeline stages remain fixed and have prior exposure to these data.
   The first cross-fit lost 29 V in 880 and changed one N in 852.
   This motivated an additional veto for close V matches in V-rich
   clusters when timing is extreme or both rhythms match with stronger
   local V support. The revised estimates reuse these records. There
   is no untouched evaluation of this final change.

## Sensitivity to retraining

The [fold results](results/dig-transfer.json) show the effect of this
last veto. On the same three folds, all 30 incorrect changes were
blocked and eight correct changes across four IDs remained. Only two
were in 852. In a separate fit excluding all SVDB records from this
layer, 6,791 training candidates remained. This recovered nine S across
three SVDB records with zero incorrect changes, including no recovery
in 852. These tests vary the training set of the final layer only.

The following comparisons cover all 1,144 windows. Each trained control
uses the same three seeds. The graph-only input control still uses
prototype distances in the decision rule. The final veto did not change
any decisions from the original full weights, but it changed the results
when the models were retrained.

| Model and decision rule | Correct changes | Incorrect changes | V lost | Groups helped |
| --- | ---: | ---: | ---: | ---: |
| Full model with initial rule | 33 | 6 | 6 | 10 |
| Full model before stress-test veto | 51 | 0 | 0 | 12 |
| Graph inputs without prototypes | 44 | 1 | 1 | 10 |
| Without alignment and consistency losses | 46 | 0 | 0 | 10 |
| Alignment without probability consistency | 37 | 1 | 0 | 10 |
| Full model with final veto | 51 | 0 | 0 | 12 |

The graph-only input control recovered 13 S in 852 and two S in
the third LTSTDB sample. Its V loss elsewhere violated the zero-loss
requirement. The small differences across selected policies are
descriptive and cannot establish superiority on a new population.

## Reproduction

Begin with the [preceding attention caches](percentile_gat.md#replication-and-use).
Keep raw ECG, annotations and intermediate arrays local. Reuse the
[archived weights](results/dig-frozen.json) by skipping training and
freezing. Regenerate artifacts in a scratch checkout.

```sh
uv run --locked --group deep python -m scripts.dig_replication
uv run --locked python -m scripts.dig_cache target fit calibrate
uv run --locked --group deep python -m scripts.dig_train
uv run --locked python -m scripts.dig_freeze
uv run --locked python -m scripts.dig_cache test long nsr ltstdb ltstdb_next ltstdb_third
uv run --locked python -m scripts.dig_report
uv run --locked --group deep python -m scripts.dig_transfer
uv run --locked python -m pytest -q tests/test_domain_graph.py
uv run --locked --group deep python -m scripts.pv_review signal.csv --leads ECG1 ECG2 --fs 128 --domain-audit --output audit.csv
```

The [window counts](results/dig-records.json) reproduce the
[grouped report](results/dig-summary.json). The optional CSV appends
nearest-neighbor distances for N, S and V, ensemble mean, standard
deviation and minimum S log odds, eligibility and decision. The example
uses two leads in mV at 128 Hz. All 2,670 decisions in the 852 CSV and
all 96 candidate minimum scores matched the offline replay.
