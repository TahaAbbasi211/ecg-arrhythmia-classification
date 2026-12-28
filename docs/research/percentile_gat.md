# Patient-relative percentiles and graph attention for S called V

The optional attention audit corrected **8 of the 80 remaining S beats
called V in SVDB 852**. All nine true V beats kept their correct calls.
The remaining 127 V calls include 72 S and 46 N, so V precision is still
only 7.09%. We used 852 to design the gate and excluded it from GAT
weight fitting. These results describe a development case.

The revised gate helped **one of 18 historical SVDB test groups**
(record 892) and **one of 80 LTSTDB patients** (record s30771).
The [previous graph audit](beat_graph.md) had helped zero in each.
We inspected historical errors before revising the gate. The revised
gate made **no changes** in a subsequent test on new intervals from the
same LTSTDB patients. Broader benefit on new patients remains unproven.
The production classifier and default CSV output are unchanged.

## Paired replay

We kept all prior peak positions and exclusions. Only a retained V call
can change to S. Each comparison uses one-to-one matching within 100 ms
and counts extra detections and missed references. The 150 ms sensitivity
analysis gave the same changes. A patient group counts as helped if at
least one additional S was correctly identified. In the table, candidates
are groups with at least one V available for the attention audit.

| Cohort | Groups | With candidates | Helped | S called V before | After | Correct V retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weight fitting | 95 | 58 | 7 | 1,289 | 1,265 | 13,680 |
| Calibration | 43 | 31 | 2 | 506 | 472 | 9,300 |
| Target 852 | 1 | 1 | 1 | 80 | 72 | 9 |
| Historical test | 143 | 31 | 1 | 685 | 679 | 24,838 |
| Additional LTDB and Long-Term AF | 19 | 15 | 1 | 166 | 163 | 24,109 |
| NSRDB | 16 | 0 | 0 | 1 | 1 | 0 |
| First LTSTDB intervals | 80 | 15 | 1 | 49 | 47 | 699 |
| Second LTSTDB intervals | Same 80 | 9 | 0 | 127 | 127 | 611 |
| All 1,058 windows | 397 | 154 | 13 | 2,903 | 2,826 | 73,246 |

The total includes development. Repeated windows were pooled by subject
within database using the prior [graph splits](beat_graph.md). Recording
IDs serve as proxies where subject mappings are unavailable. Earlier
pipeline stages used some of these datasets. No window or patient group
lost V recall or showed a decline in the monitored class metrics at
either tolerance. N and F counts were unchanged. There are no F references
in 852, so this record provides no evidence about F recall.

| Metric | 852 before | 852 after | SVDB test before | SVDB test after |
| --- | ---: | ---: | ---: | ---: |
| S precision | 80.349% | 81.013% | 63.037% | 63.178% |
| S recall | 57.321% | 59.813% | 44.626% | 44.898% |
| S F1 | 66.909% | 68.817% | 52.257% | 52.492% |
| V precision | 6.667% | 7.087% | 93.311% | 93.542% |
| V recall | 100% | 100% | 81.041% | 81.041% |

Across all 78 SVDB groups, S called V fell from 1,020 to 987 across
eight groups. Of the 101 S errors in the 18 historical test IDs,
87 reached the model and six passed the final gate. Removing 892 removes
the entire test gain. Across the two LTSTDB intervals, 141 of 176 S
errors reached the model. Nine passed eligibility and two exceeded the
decision threshold. Both were from the first interval of s30771.

## Model and decision rules

The graph contains two hops of temporal and morphology neighbors.
We added six empirical midranks to its 38 features. Coupling and pause
are ranked separately against retained N and S predictions in the same
window. Width and distance from the normal template are ranked against
neighboring N positions, including repeated links. Fewer than five N
positions triggers a fallback to all neighbor positions. The graph uses
the complete recording window and future beats. This is offline analysis.

We sampled 9,420 candidates from 58 fitting groups with subject balancing
within S, V and other outcomes. Their sampling masses were 50%, 30% and
20%. Each of five seeds trained two attention layers with 20 and 12
channels, learned relation embeddings and a three-way output. AdamW used
a learning rate of 0.003, weight decay of 0.025 and batches of 160.
The standard family ran 500 steps. The regularized family ran 360 steps
with 20% feature dropout shared across nodes and 3% label smoothing.
NumPy export was checked against PyTorch during training.

Each seed scores S against the combined alternatives in log odds.
We subtract one seed standard deviation from the mean and require a
positive minimum in the family used. This is a disagreement heuristic.
It carries no calibrated probability guarantee. The [revised gate](../../src/gat_guard.py)
requires a pause above the N 80th percentile, width below the 90th
percentile and a cluster V fraction below 20%. It also checks coupling,
local support and rhythm. A separate route requires agreement of both
families when primary rhythm checks fail. A close normal template with
stronger S support allows the regularized cutoff to fall from 1 to 0.75
if the standard mean is positive.

## Policy selection and controls

Commit `6a1c01b` locked the weights and original gate before historical
evaluation. That gate lost three true V beats in SVDB 880 and 892 and
changed two N beats in AF windows. Commit `5e7335e` revised the gate
after inspecting historical outcomes, before scoring the second LTSTDB
intervals. The following comparisons include development and both
LTSTDB intervals. Controls keep the learned weights fixed.

| Rule | S recovered | Incorrect changes | V lost | Groups helped |
| --- | ---: | ---: | ---: | ---: |
| Original gate | 104 | 5 | 3 | 19 |
| Fixed ratios for gate comparisons, rank features retained | 101 | 8 | 3 | 18 |
| Ensemble means without disagreement checks | 96 | 8 | 4 | 15 |
| Uniform neighbor weights at inference | 67 | 1 | 0 | 14 |
| Revised gate with learned attention | 77 | 0 | 0 | 13 |

In an additional [transfer test](results/gat-transfer.json), we removed
all SVDB examples from GAT fitting and retrained both families on 6,796
candidates from 28 groups. The earlier pipeline and revised gate stayed
fixed. This recovered the same six S in the 18 test IDs. Across all SVDB
it recovered 24 S, changed three N and lost 14 V, all 14 in record 841.
We rejected that model. The strong dependence on training composition
limits any interpretation of the zero losses in the main replay.

## Replication and use

For each of 86 [Long-Term ST Database](https://physionet.org/content/ltstdb/1.0.0/)
recordings we excluded previously sampled ten-minute blocks, including
the first graph study interval. We chose the remaining complete block
with the most annotated S, breaking ties by V count and earliest start.
This enriches S prevalence. The [manifest](../../configs/gat-ltstdb.json)
fixes offsets and signal checksums. The second sample is a temporal test
on the same 80 patients. Among 214 candidates it contained 115 S called V
and none met all eligibility checks. The original gate would have
recovered two there but failed the historical V constraint.

Start with the [existing graph caches](beat_graph.md#additional-evaluation-and-reproduction).
The [frozen ensembles](results/gat-frozen.json) let you skip the two
training commands and freeze step. Use a scratch checkout to regenerate
artifacts. The replication step fetches selected ranges and annotations.
Keep raw signals and training arrays local.

```sh
uv run --locked --group deep python -m scripts.gat_train
uv run --locked --group deep python -m scripts.gat_train --regularized
uv run --locked python -m scripts.gat_freeze
uv run --locked --group deep python -m scripts.gat_replication
uv run --locked python -m scripts.gat_report
uv run --locked --group deep python -m scripts.gat_transfer
uv run --locked python -m pytest -q tests/test_percentile_gat.py
uv run --locked --group deep python -m scripts.pv_review signal.csv --leads ECG1 ECG2 --fs 128 --attention-audit --output audit.csv
```

The [per-window counts](results/gat-records.json) reproduce the
[group summary](results/gat-summary.json). The optional CSV includes
three percentiles, both ensembles' mean and standard deviation, the
adjusted gate score, eligibility and the final decision. The gate score
is blank if no route is available. The example uses two leads in mV
sampled at 128 Hz. All 2,670 decisions in the 852 CSV matched the cached
replay, including the 104 candidates scored by the attention models.
