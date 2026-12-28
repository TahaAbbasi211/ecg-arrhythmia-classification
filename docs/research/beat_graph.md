# Temporal graphs for S beats classified as V

The optional graph audit corrected **16 of the 96 remaining errors in
SVDB 852**. All nine true V beats were preserved. We used 852 to design
the decision criteria and select the ensemble. Its signals and labels
were excluded from gradient training. Its improvement is a case study.

In the 178 historical patient groups outside graph development, six S
beats were recovered across four Long-Term AF recordings. The first
version also changed one N to S. After inspecting this error we added a
local rhythm check and repeated the evaluation. The final rule made no
changes on the subsequent 80-patient LTSTDB evaluation. **Benefit on
new patients remains unconfirmed.** The deployed model is unchanged.

## Comparison with the [timing audit](pt_timing.md)

All comparisons use the same peak grid and exclusions. We matched
detections one-to-one within 100 ms and included missed references and
unmatched calls. The sensitivity analysis used 150 ms. Only V decisions
can change, and the sole alternative is S. No prediction feeds back into
the graph.

| Measure | 852 before | 852 after | All SVDB before | All SVDB after |
| --- | ---: | ---: | ---: | ---: |
| S classified as V | 96 | 80 | 1,053 | 1,020 |
| S precision | 78.873% | 80.349% | 74.583% | 74.693% |
| S recall | 52.336% | 57.321% | 46.549% | 46.819% |
| S F1 | 62.921% | 66.909% | 57.322% | 57.559% |
| V precision | 5.960% | 6.667% | 85.166% | 85.462% |
| V recall | 100% | 100% | 81.706% | 81.706% |

V precision remains low in 852. Of the 135 remaining V calls, 80 are
S, 46 are N and nine are V. The N and F metrics were unchanged in every
window. Record 852 had no F references. SVDB had 23 F references and
zero correct F calls. V classified as S remained at 425 in SVDB.

| Evaluation group | Patient groups | Windows | S called V before | After | Correct V preserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weight fitting | 95 | 319 | 1,308 | 1,289 | 13,680 |
| Calibration | 43 | 141 | 512 | 506 | 9,300 |
| Target 852 | 1 | 1 | 96 | 80 | 9 |
| Historical test | 143 | 295 | 686 | 685 | 24,838 |
| Additional LTDB and Long-Term AF | 19 | 114 | 171 | 166 | 24,109 |
| NSRDB | 16 | 16 | 1 | 1 | 0 |
| New LTSTDB blocks | 80 | 86 | 49 | 49 | 699 |
| Total including development | 397 | 972 | 2,823 | 2,776 | 72,635 |

The final replay made 47 correct changes across 16 patient groups and
zero incorrect changes at both tolerances. The table gives counts at
100 ms. The total is descriptive and includes training and calibration.
Identifiers link repeated hours within a database. We use patient mappings
for European ST-T, INCART and LTSTDB and recording IDs as proxies where
subject identifiers are unavailable. The splits pertain to this graph
layer. Earlier stages used several of these datasets.

## Where the recovery stops

In all 78 SVDB recordings, six benefited. Removing 852 leaves 17 of 33
corrections. The six records were 828, 842, 852, 853, 890 and 894.
For the 18 SVDB records excluded from development, all 101 errors remain.
The table counts true S beats at each step after the predictions were
fixed. Rows overlap.

| Group | S called V | Graph candidates | Pass morphology and rhythm checks | Corrected |
| --- | ---: | ---: | ---: | ---: |
| SVDB 852 | 96 | 89 | 46 | 16 |
| SVDB test | 101 | 87 | 0 | 0 |
| Historical groups outside development | 858 | 385 | 11 | 6 |
| LTSTDB | 49 | 26 | 0 | 0 |

The pass count precedes the score cutoff and final irregular-rhythm
check. Changing the score cutoff alone cannot recover the missed S
beats in the SVDB test subset or LTSTDB. A useful next experiment is
to compare patient-relative coupling and QRS width percentiles against
these fixed limits on a further patient split.

## Model and safeguards

- Track amplitude, slope, width and change in the two synchronized QRS
  shapes for each retained beat. Combine normalized two-lead waveform
  and derivative profiles. Fit deterministic spherical k-means with up
  to ten clusters within the recording. Cluster IDs are local. Only
  statistics and edges derived from them enter the classifier.
- Each retained beat connects to itself, the preceding and following
  beats, and the preceding and following members of its own cluster.
  Missing neighbours use self loops. The two-hop input has five ordered
  relations per hop and 38 features per node. The offline implementation
  uses future context and prediction-derived N, S and V anchors.
- Train two layers of relation-specific message passing. Each layer
  concatenates incoming features in fixed edge order, then applies a
  learned affine map and tanh. The shared layers have widths 20 and 12.
  The output classes are S, V and all other reference outcomes.
  Each of three seeds (13, 43 and 83) uses 500 AdamW steps, batch size
  192 and learning rate 0.002. Draw patients uniformly within each
  reference stratum with masses 50% S, 30% V and 20% other. The 9,439
  training candidates came from 58 groups. The 5,717 calibration
  candidates came from 31 groups. The 120 candidates in 852 were used
  for policy selection along with both development sets.
- Subtract the seed standard deviation from the mean S log odds in
  each architecture. Average these margins across the full graph,
  adjacent-beat graph and node-only model. Use a minimum margin of 0.4
  with close S timing and otherwise require both the full graph and
  ensemble margins to exceed 2.5. Each model comparison recalibrates
  its cutoffs on development errors. These margins are empirical scores.
- Commit `273cf34` fixed the models and cutoffs. The 178 separate
  historical groups included 46 with candidates. The ensemble recovered
  one S in AF 121, two in 06, one in 08 and two in 101. It also changed
  one N in AF 203. In commit `8a51c91`, when mean absolute RR departure
  from the recording median exceeded 20%, we required the preceding
  interval to be shorter than 65% of the local mean. This removed the
  incorrect change. Results on these groups after revision are retrospective.

| Diagnostic comparison | 852 correct / wrong | Historical groups outside development correct / wrong |
| --- | ---: | ---: |
| Node features alone | 0 / 0 | 2 / 0 |
| Adjacent beats | 0 / 0 | 4 / 0 |
| Adjacent and recurrent QRS edges | 9 / 0 | 4 / 1 |
| Ensemble before local rhythm check | 16 / 0 | 6 / 1 |
| Final ensemble | 16 / 0 | 6 / 0 |

Only the final ensemble includes the extra veto. All variants retain
the same node features, including cluster statistics and beat-to-beat
distances. These comparisons address message passing and threshold
selection together.

## Additional evaluation and reproduction

After the revision we selected one ten-minute block per recording in
the [Long-Term ST Database](https://physionet.org/content/ltstdb/1.0.0/).
We excluded the previously archived first and F-enriched blocks. We
chose the remaining complete block with the most S references, breaking
ties by V count and then earliest time. This selection favors S-rich
intervals. Previous research used other intervals from this database.
The new blocks contain 3,375 S and 743 V references. Fifteen patient
groups contributed 229 candidates. None passed all eligibility checks.

Start from the [timing caches](pt_timing.md#reproduction). Use both
leads in the same order as the preceding audit. The LTSTDB command
retrieves headers, annotations and selected signal ranges from PhysioNet
and verifies the [manifest](../../configs/tg-ltstdb.json). Keep raw data
and intermediate arrays local. The training and freeze commands can be
skipped to reuse the [archived models](results/tg-frozen.json). Use a
scratch checkout when regenerating them.

```sh
uv run --locked python -m scripts.tg_cache target fit calibrate test long nsr
uv run --locked --group deep python -m scripts.tg_train
uv run --locked python -m scripts.tg_freeze
uv run --locked python -m scripts.tg_ltstdb
uv run --locked --group deep python -m scripts.tg_external
uv run --locked python -m scripts.tg_report
uv run --locked python -m pytest -q tests/test_beat_graph.py
uv run --locked --group deep python -m scripts.pv_review signal.csv --leads ECG1 ECG2 --fs 128 --graph-audit --output audit.csv
```

The [record counts](results/tg-records.json) reproduce the
[grouped report](results/tg-summary.json). The optional CSV mode
adds local cluster ID and mass, adjacent QRS distances, graph and
ensemble margins, and the final decision. The example uses two leads
in mV sampled at 128 Hz. All 2,670 peaks and decisions in the 852 CSV
matched the offline replay. Default CSV output remains unchanged.
