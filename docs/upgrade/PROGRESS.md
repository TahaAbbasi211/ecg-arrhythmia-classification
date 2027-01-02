# BioVanta upgrade

0 IN PROGRESS — clean main 2facb76a1a9c8a032b2ff8e765f3f9077df3bc1a. 1–16 NOT STARTED.

0 VERIFIED. 1 IN PROGRESS.

1 PARTIALLY VERIFIED — 81 original and 2 new tests pass, Ruff clean, asset gate passed. Isolated legacy and clean sync running. 2 IN PROGRESS.

1 VERIFIED locally including legacy parity on 500 random inputs (absolute 1e-6). 2 PARTIALLY VERIFIED — MITDB 48 and SVDB 78 validated, NSTDB fetching, training started. 3 IN PROGRESS.

2 VERIFIED on 48/78/15 recordings. Rebuilt 249978-byte candidate in runs. 3 PARTIALLY VERIFIED — A matches historical matrix, B includes 232, protocol tests pass. C and D running. 4 IN PROGRESS.

3 A/B/D VERIFIED. 4 grouped experiments running. 5 VERIFIED sample perturbations and 12 noise ECGs. Rolling RMS REJECTED AFTER EXPERIMENT due to lost peaks. 6 initial quality REJECTED AFTER EXPERIMENT (all scores 100), revised drift and curvature check in progress. 7 Python logit decomposition VERIFIED, Dart pending. 8 IN PROGRESS.

3 C VERIFIED, four outer patient folds. 4 paired ablations completed, diagnostics resumed after OOF generation. 6 curvature/slow-drift heuristic and synthetic tests passed. 7–8 VERIFIED Python attribution and reliability checks. Temperature scaling REJECTED AFTER EXPERIMENT. 9 PARTIALLY VERIFIED three epochs each on CPU. 10 VERIFIED desktop batch and ONNX comparison. 11 IN PROGRESS.

11 PARTIALLY VERIFIED — 79 widget and parity tests, cancellation revision in test, debug APK dependency downloads running. 12 VERIFIED Streamlit AppTest. 13 PARTIALLY VERIFIED simulator, physical sensors unverified. 14 IN PROGRESS including clean locked environment and extended fixtures. 15 IN PROGRESS.

11 PARTIALLY VERIFIED — Flutter analyze clean, 80 tests, corrected Android PdfDocument cleanup, debug ARM64 build succeeded with bundled checksums verified. 12 VERIFIED health 200 and AppTest. 14 VERIFIED 93 tests with torch, clean uv 92 plus 1 optional skip and legacy parity. 15 IN PROGRESS reports. 16 IN PROGRESS locked training check.

## Final local checkpoint

| Phase | Status | Outcome |
|---|---|---|
| 0 | VERIFIED | Base commit, tests, production hashes and desktop measurements recorded. |
| 1 | VERIFIED | Locked install and isolated legacy parity passed locally. Remote CI is unverified. |
| 2 | VERIFIED | 141 records checked. Training with scikit-learn 1.9.1 and 1.10.0 produced identical candidate JSON. |
| 3 | VERIFIED | Conventional, patient-independent, grouped and external protocols executed. |
| 4 | VERIFIED | Measured grouped alternatives and S errors. No replacement selected. |
| 5 | VERIFIED | Paired stress experiments completed. Rolling RMS lost peaks. |
| 6 | PARTIALLY VERIFIED | Quality heuristics tested across runtimes. Severe noise can pass. |
| 7 | VERIFIED | Tree path contributions checked numerically in both runtimes. |
| 8 | VERIFIED | Held-out calibration and rejection studied. No calibration deployed. |
| 9 | PARTIALLY VERIFIED | Short CPU experiments on one development fold. Generalization unverified. |
| 10 | PARTIALLY VERIFIED | ONNX and desktop results available. Mobile resource measurements pending. |
| 11 | PARTIALLY VERIFIED | Flutter analysis, tests and ARM64 debug build passed. Physical PDF and device checks pending. |
| 12 | VERIFIED | Local AppTest and HTTP health passed. |
| 13 | PARTIALLY VERIFIED | Buffered playback measured. Causal streaming and BLE unverified. |
| 14 | PARTIALLY VERIFIED | Python, Dart, cross-language fixtures and data benchmarks run. Device validation outstanding. |
| 15 | VERIFIED | English documentation, research records and release notes prepared. Local links checked. |
| 16 | PARTIALLY VERIFIED | Clean locked test and rebuild completed. No release signing, external CI or upload. |

See the [verification record](VALIDATION_REPORT.md) for commands and outcomes and the [handoff](FINAL_UPGRADE_REPORT.md) for remaining gates. Automatic review blocked recursive cleanup of ignored .venv-locked, .venv-verify and runs/edge-libs directories. They remain local.

## S follow-up

VERIFIED locally. [Experiments and reproduction](../research/s_specialist.md) cover ten configurations, nine averages, two grouped partitions, nested limits, leave-one-out and duration checks. All V labels stayed fixed. REJECTED AFTER EXPERIMENT for deployment. Full substitution failed B, and both bounded candidates failed on INCART. Original mobile and web assets remain unchanged.

The optional INCART download recovered from a truncated response after extending retry handling. The plotting code uses a noninteractive Figure to avoid an observed Tk teardown failure during Streamlit tests. After fixes, 108 Python tests passed with PyTorch. The locked environment passed 107 and skipped the optional PyTorch test. Ruff checks passed. No Flutter or production model changes.

## P-region and RR follow-up

VERIFIED locally for [patient-grouped research](../research/p_hybrid.md). The four-fold study used 54 development patients. The independent EDB test used 79 subjects, including all repeat recordings. The primary CNN ensemble was REJECTED AFTER EXPERIMENT for deployment. Full S F1 increased from 0.0514 to 0.0767. Full N precision fell by 0.104 percentage points. V predictions were unchanged. Retain the original web and mobile assets.

The full Python suite passed 119 tests with PyTorch and produced one Dash plugin warning. The locked default environment passed 117 with two optional tests skipped. Ruff and the deployed asset verification passed. The local CSV comparison ran on the record 100 sample with all three research models. Each returned 73 paired labels with zero changes.

Both secondary tree models met the pooled checks on EDB. RR alone had the highest full S F1 at 0.0799. RR with shape features had fewer patients with reduced full N F1 (2 of 79 versus 16 of 79). Full S precision stayed below 0.05 for all models. Neither secondary result authorizes a production change.

## R-peak confirmation

VERIFIED locally for [offline research](../research/r_confirmation.md). The conservative policy preserves N and V decisions by construction. The broader policy failed the new long-term study. Keep the current deployment assets unchanged. The research CSV output retains original labels for review.

All 127 tests passed with PyTorch, with one third-party Dash warning. The locked default environment passed 125 and skipped two optional tests. Ruff and the model registry checks passed. The sample CSV returned 73 labels with no suppression. Comparing accelerated and portable results on MIT-BIH record 232 gave exact agreement on 1,854 classified peaks including 24 S-only and 59 broad suppressions.

## N/S classification after peak confirmation

[Research results](../research/ns_rhythm.md) cover three specialist models, six policies, nested selection on 54 patients and retrospective comparison on 196 recordings. No policy passed every check. Preserve the current production assets.

The full suite passed 137 tests with one Dash plugin warning. The locked environment passed 135 with two optional skips. After a Windows Tk teardown failure, the test suite defaults to the headless Agg backend. Ruff and the deployed asset verification passed. The CSV sample gave 73 unchanged classifications. The portable and accelerated paths agreed on 6,501 events in records 219, 222 and 232.

## Multiclass screening

[Five-class screening](../research/vf_guard.md) improved S precision on a new 72-hour test and three retrospective cohorts. It made no changes on strict DS2. The deployed model remains unchanged. The research export and paired CSV tool are local.

All 146 tests passed with one Dash plugin warning. The locked environment passed 144 with two optional skips. Ruff and deployed asset verification passed. WFDB emitted deprecation warnings for its legacy readers.

## Fusion review and hard negatives

[Retrospective results](../research/fusion.md) cover three binary specialists and a two-model combination. The secondary rule added 1,036 correct S to N changes beyond the prior multiclass screen. F review regressed on long-term ECG. Keep the existing deployment and use the research CSV only for review.

The full suite passed 156 tests with one Dash plugin warning. The locked environment passed 154 with two optional skips. Ruff and the deployed asset check passed. The sample produced 73 events without fusion flags. Paired portable checks covered 6,245 classified beats.

## V and F sequence classification

The [hybrid study](../research/vf_sequence.md) preserved every five-class N and S decision. Combined errors declined on strict DS2 and European ST-T but increased on SVDB and long-term ECG. Retain the current production assets. Trained checkpoints and the sample CSV remain local.

All 164 tests passed with one Dash plugin warning. The locked environment passed 159 with five optional skips. Ruff and deployed asset verification passed. The portable and cached paths agreed across 16,308 classified events in three recordings.

## Contrastive V/F replay

The [contrastive study](../research/vf_contrast.md) lowered combined V/F errors on both target cohorts while preserving N and S for every unit. The prior hybrid remained ahead on strict DS2 and European ST-T. Keep deployment unchanged. Use the optional `--contrastive` flag in the research CSV tool to compare decisions.

The full suite passed 171 tests with one Dash plugin warning. The locked environment passed 162 with nine optional skips. Ruff and deployed asset verification passed. The sample retained all original columns. Portable checks covered 7,675 events and 1,599 eligible scores per seed.

## Mixture of experts

The [V/F mixture](../research/vf_moe.md) produced 70, 169, 28 and 1,633 pair errors on strict DS2, European ST-T, SVDB and long-term ECG. Every original five-class N and S call was preserved. The CSV tool supports `--moe`. Portable checks covered 5,786 events and 63 disputed scores. All 176 tests passed with one Dash plugin warning. The locked environment passed 167 with nine optional skips. Ruff and deployed assets passed verification.

## Patient-separated gate check

The [follow-up analysis](../research/vf_gate_validation.md) covered 54 subjects. Of 88 labeled V/F disputes, separate gate fits covered 59 and the original Transformer fallback covered 29. The full suite passed 178 tests with one Dash plugin warning. The locked environment passed 169 with nine optional skips. Ruff and asset checks passed. Repeating training and validation reproduced all three JSON files byte for byte.

## Multi-resolution V/F training

The [multi-resolution study](../research/vf_multirate.md) completed 28 fits, including both directions of source transfer. The frozen two-model rule reduced errors on SVDB and long-term ECG, lost two correct F on strict DS2 and kept N and S decisions fixed. The research CSV supports `--multirate`. Portable parity covered 9,357 events. All 184 tests passed with one Dash plugin warning. The locked environment passed 173 with 11 optional skips. Ruff and deployed assets passed verification.

## Test-time adaptation and V/F prototype learning

The [prototype study](../research/vf_adapt.md) completed four patient folds, a full metric refit and two five-cohort replays. The new CSV option `--adapt` exposes the research comparisons. Label parity covered 4,930 events. All 190 tests passed with one Dash plugin warning. The locked environment passed 179 with 11 optional skips. The deployed model remains unchanged.

## Self-supervised pretraining and patient invariance

The [self-supervised study](../research/vf_ssl.md) completed 84 fits and audited five cohorts. The offline CSV supports `--ssl` for F review with separate uncertainty flags. Portable parity covered 7,544 events. All 195 tests passed with one Dash plugin warning. The locked environment passed 182 with 13 optional skips. Ruff and deployed assets passed verification. The production classifier remains unchanged.

## Multi-task learning and F recall

The [N-to-F recovery study](../research/f_recall.md) completed 25 fits and two five-cohort replays. The offline CSV includes `--recover-f`. Portable parity covered 4,930 events and 4,480 scores. All 200 tests passed with one Dash plugin warning. The locked environment passed 186 with 14 optional skips. Ruff and deployed assets passed verification. The production classifier remains unchanged.

## Multi-lead fusion and cross-lead attention

The [two-lead study](../research/multilead.md) completed 20 original fits and 24 sensitivity fits.
The offline CSV supports `--second-column`. The external replay covered LTSTDB, audited SDDB
and strict MIT-BIH DS2. The primary rule left all external labels unchanged. A single-seed
control recovered two additional F in selected windows. All 206 tests passed with one Dash
plugin warning. The locked environment passed 190 with 16 optional skips. Deployed assets
were verified and remain unchanged.

## Patient-diverse Group DRO

The [Group DRO study](../research/group_dro.md) covers 40 fits, 440 held-out recordings
or blocks and patient-level checks. The research CSV accepts `--group-dro` with two synchronized
leads. Portable parity covered 3,248 events and 2,814 scores. All 214 tests passed with one Dash
plugin warning. The locked environment passed 196 and skipped 18 optional tests.
Ruff and the deployed asset verification passed. Production remains unchanged.

## Patient-specific few-shot learning

The [few-shot study](../research/few_shot.md) completed 25 fits and replayed five independent
evaluation sources. CSV review now supports `--few-shot` and `--support`. All 226 tests passed
with one Dash plugin warning. The locked environment passed 207 tests with 19 optional skips.
Ruff and the deployed asset verification passed. Production remains unchanged.

## Sequential active review

The [active review study](../research/active_learning.md) trained two F rankers
in four disjoint folds plus two refits and evaluated 5, 10 and 15 requests.
The original 15-request rule failed to recover external F. Exploratory consensus
at five requests preserved N, S and V, with gains in three sources. Review is
available offline through `--active-budget` and `--active-consensus`.
All 237 tests passed with one Dash plugin warning. The locked environment
passed 218 tests and skipped 19 optional tests. The patient audit, Ruff and
asset verification passed. Production remains unchanged.

## Bayesian active review

The [adaptive budget study](../research/bayesian_review.md) evaluated sequential
review across five external sources. The offline CSV command now accepts
`--adaptive-budget` for exploratory ranker confirmation and V correction.
The patient audit and a full SVDB 873 review replay passed. All 249 tests
passed with one Dash plugin warning. The locked environment passed 230 and
skipped 19 optional tests. Ruff and deployed asset verification passed.
Production remains unchanged.

## Temporal context and calibration

The [temporal review study](../research/temporal_review.md) adds a research-only
`--temporal-review` flag. The first 40 newly evaluated records informed a
revised confidence check. In a separate 16-record confirmation sample,
the 33 F alarms remained unchanged. No F reference was available in these
new arms. The historical replays preserved N, S and V under the revised rule.
The patient audit and ST Change 327 CSV parity check passed. All 257 tests
passed with one Dash plugin warning. The locked environment passed 237 and
skipped 20 optional tests. Ruff and asset verification passed.

## Patient-level conformal review

Added [selective F review](../research/conformal_review.md), a frozen EDB
calibration, the Leipzig acquisition manifest and an offline CSV mode.
Of 160 expert-annotated F beats, automatic detection fell from 42 to 23
while false alarms fell from 103 to 21. Mean eligible patient loss was
14.3% against a 10% target. Keep the system research-only. The model assets
were verified unchanged. Full tests passed 266 with a Dash warning. The
locked suite passed 246 and skipped 20 optional tests. Ruff and the
patient-level report replay passed.

## Domain-adaptive fusion scoring

Trained three hierarchical experts and a patient-profile calibrator. The
[study](../research/domain_review.md) includes full-timeline paired replays,
exported parameters and the guarded offline CSV option. The initial rule
lost five correct V calls. The revision maintained N, S and V in every arm
but did not improve the independent Long-Term ST confirmation. Production
is unchanged. Full tests passed 278 with one Dash warning. Locked tests
passed 258 with 20 optional skips. Ruff and release asset checks passed.

## Patient-balanced metric learning and hard-example replay

Added the [metric study](../research/metric_replay.md), portable encoders
and optional offline CSV review. The paired selector lost one correct V.
The later sparse rule made one direct F correction in Long-Term ST and
deferred two SVDB errors. No new automatic F detection was made in SVDB.
The 56 additional negative controls showed no change. Keep the release
model unchanged. Full tests passed 289 with one Dash warning. The locked
suite passed 267 and skipped 22 optional tests. Ruff and asset checks passed.

## Multiscale temporal F review

Added the [patient-level Transformer study](../research/temporal_fusion.md),
six checkpoints and optional CSV verification. The development guard found
no automatic rule. The frozen queue located two SVDB F beats from different
patients. An exploratory ordering located five across four patients with
perfect confirmation. The single-scale control found the same five with
fewer requests. Automatic decisions and release assets are unchanged.
Full tests passed 297 with one Dash warning. The locked suite passed 272
and skipped 25 optional tests. Ruff, report replay and asset checks passed.

## Adaptive residual review for N calls

Added three [residual review modes](../research/residual_student.md) to
the offline CSV workflow. Across 16 additional Long Term AF records and
two new F-positive NSRDB recordings, compact review surfaced the same
single F as a fixed teacher queue with 26 requests versus 54. The primary
adaptive queue missed it. No production or automatic decisions changed.
CSV confirmation on SVDB 806 and 875 changed only the requested N beat.
Full tests passed 308 with one Dash warning. The locked suite passed 281
and skipped 27 optional tests. Ruff, replay and release asset checks passed.

## Sequential morphology and disagreement review

Added [one-at-a-time review](../research/change_review.md) for one or two
leads. The frozen sensitive selector found six F in 336 SVDB requests
across five patients. One newly examined patient had reviewed F references.
The same selector surfaced two of three missed F on this patient.
The exploratory extension recovered three more SVDB F from one patient.
These are simulated reviewer-assisted corrections. Automatic decisions
remain unchanged. CSV replay passed on 873 and single-lead replay on slp61.
Full tests passed 319 with one Dash warning. Locked tests passed 292 with
27 optional skips. Ruff, report replay and deployment asset checks passed.

## Patient-specific graph review

Added optional [graph review](../research/graph_review.md) with Bayesian
query filtering and per-beat confirmation. The frozen policy saved 163
of 562 requests at the same pooled yield of 35 F, but reached three fewer
records. Exploratory coverage found 33 in 421 requests across the original
14 records. No new patients or automatic changes. Replayed graph-coverage
on two-lead 873 and single-lead slp61. Full tests passed 330 with one Dash
warning. Locked tests passed 303 with 27 optional skips. Ruff, report
replay and deployment asset checks passed.

## Diverse active review with hierarchical priors

Added [diversity-aware review](../research/diverse_review.md) with a
submodular coverage score and patient-specific Bayesian updates. Verified
the primary comparison and exploratory policies across six prior cohorts
and 24 additional F-positive patients. These patients were outside graph
development but appeared in earlier project studies. No policy met all
goals externally. The default and automatic classifier remain unchanged.
Replayed Outreach on two-lead 873 and single-lead slp61. Full tests
passed 344 with one Dash warning. Locked tests passed 317 with 27 optional
skips. Ruff, report replay and deployment asset checks passed.

## Shared-budget contextual bandits

Added [patient-local online review](../research/bandit_review.md) and
a separate CSV command for multiple patients. The exploratory Economy
policy retained 26 Long-Term ECG hits in 48 requests. At 47 requests
each, European ST-T and Leipzig maintained 15 hits each and reached
one more patient each than graph coverage. Independent confirmation is
still needed. The two-patient smoke test completed six queries with three
verified corrections. Full tests passed 358 with one Dash warning. Locked
tests passed 331 with 27 optional skips. Ruff, report replay and deployment
asset verification passed. Existing defaults remain unchanged.

## Conservative review and simulated second reads

Added a separate [conservative queue](../research/conservative_review.md)
with budgeted second reads and a sequential doubly robust estimator.
Economy used 499 reads. Conservative used 496 and the exploratory repeated
negative rule used 492 with the same 30 beneficiaries under correct replies.
No new patients or automatic changes. Replayed a three-read two-patient
CSV batch with an F confirmation. Full tests passed 375 with one Dash
warning. Locked tests passed 348 with 27 optional skips. Ruff, estimator
replay and deployment asset checks passed.

## Reader reliability and second opinions

Added an [offline research queue](../research/reviewer_consensus.md)
and replayed eight cohorts with seven error scenarios. A second run
used 512 new moderate error draws on the same recordings. Verified
a two-record SVDB batch with simulated responses, including an F/V
disagreement that preserved V. Full tests passed 392 with one Dash
warning. Locked tests passed 365 with 27 optional skips. Ruff and
deployment asset verification passed. Production defaults unchanged.

## Reviewer drift and class safeguards

Added [monitored research queues](../research/reviewer_drift.md) with
conservative Bayesian evidence and V safeguards. Replayed eight existing
cohorts under fixed read caps and simulated changes in reviewer quality.
Verified the offline coordinator on two SVDB recordings with conflicting
F/V answers and checked the screened queue on three derived timelines.
Full tests passed 418 with one Dash warning. Locked tests passed 391
with 27 optional skips. Ruff and deployment asset verification passed.
No changes to production inference or the default research queue.

## Distributionally robust reviewer allocation

Added four optional [weighted reviewer queues](../research/reviewer_weighting.md)
and replayed mirrored changes in reviewer quality at the original 499-read
cap. Cross-checked the allocation solver against linear programming
and exercised 16-slot coordinator replays on four derived SVDB timelines.
All 450 tests passed with one Dash warning. The locked environment passed
423 tests with 27 optional skips. Ruff and deployment asset checks passed.
Production inference and default research routing are unchanged.

## Patient-level calibration for reviewed V calls

Added the optional [group_safe review mode](../research/group_safety.md)
and an audit of every record and cohort under nine reviewer scenarios.
The final rule preserved Symmetric's F recovery on all three paired
streams. Gains were concentrated in SVDB and European ST-T. Production
inference and the default research queue remain unchanged.
A 16-read CSV replay passed. All 461 tests passed with one Dash warning.
The locked run passed 434 tests with 27 skips. Ruff and deployment
asset verification passed.

## Two-comparator non-inferiority study

Added a patient-balanced counterfactual decision model, paired replay
and exact simultaneous tests against Screened and Symmetric. Acquired
and verified 28 additional Long Term AF recording prefixes. Confirmed
9,444 portable detection and classification results on three records.
The [study](../research/safe_improvement.md) failed the joint acceptance
criterion. The candidate remains offline and production is unchanged.
All 470 tests passed with one Dash warning. The locked environment
passed 443 tests with 27 skips. Ruff and asset verification passed.

## Peak validation during AF artifact periods

Added an offline [two-lead peak audit](../research/peak_validation.md)
with adaptive timing, channel quality estimates and periodic artifact
detection. Tested 72 AF identifiers, strict DS2 and SVDB. Verified CSV
outputs for 2,877 detections in record 74 and 8,128 in 114. The production
pipeline and review queues remain unchanged. All 480 tests passed with
one Dash warning. The locked environment passed 453 tests with 27 skips.
Ruff and deployment asset verification passed.

## QRS morphology and temporal consistency

Added an optional [QRS audit](../research/qrs_validation.md) to the
offline two-lead CSV tool. The study covers two additional half-hours
on each of 56 AF recordings. CSV results agreed on 7,009 detections.
The deployed pipeline and default research outputs remain unchanged.
All 485 tests passed with one Dash warning. The locked environment
passed 458 tests with 27 optional skips. Ruff and deployment asset
verification passed.

## Reclassification with patient-specific normal templates

Added [offline beat reclassification](../research/beat_reclassification.md)
and optional CSV evidence with `--beat-audit`. The two additional
Long-Term AF windows and European ST-T control cover 101 hours.
The revised rule retained all correct V detections and preserved N, S
and F metrics in every evaluated window. S recovery remains unconfirmed
in the last temporal block. The production pipeline is unchanged.
The main environment passed 491 tests with one Dash warning. The
locked environment passed 464 with 27 optional skips. Ruff and
deployment asset verification passed.

## Pre-QRS and rhythm evidence

The [new offline audit](../research/p_rhythm.md) adds an optional
`--rhythm-audit` CSV mode. It corrected 95 N and four S beats in
112 additional hours of Long-Term AF, preserving all 5,206 correct V
calls. Coverage rose from seven to 15 of 56 subjects. No new S
correction was found in the held-out SVDB subset. The default CSV
and deployment remain unchanged.

The main suite passed 497 tests before the archive check was added.
All seven tests of the final rhythm module passed on rerun. Dash
emitted a deprecation warning. The locked suite passed 471 tests with
27 skips. Ruff, deployment asset verification and independent replay
of the frozen calibration and grouped summaries passed.

## Patient-specific S/V morphology clusters

The [offline S/V study](../research/sv_clusters.md) added an optional
`--sv-audit` CSV mode. Four SVDB rotations recovered five S beats in
three recordings with no other changes. The sixth Long-Term AF hour
added one S correction and preserved 3,099 correct V calls. INCART
had no S beats called V and no changes. The production pipeline and
default CSV remain unchanged.

The main suite passed 505 tests with one Dash warning. The locked
suite passed 477 with 28 skips. Ruff and deployment asset verification
passed. CSV replay matched all 9,733 decisions in three SVDB recordings.

## Residual P timing and altered QRS morphology

The [timing audit](../research/pt_timing.md) adds an optional
`--pt-audit` CSV mode. It recovered 14 of 110 S beats called V in
SVDB 852 and 24 of 1,077 across SVDB. All 27 changes across 886
windows were correct at both matching tolerances. The extra 114 hours
of long-term recordings and 16 new NSRDB hours had no final changes.
The deployment and default CSV remain unchanged.

All 512 tests passed with one Dash warning. The locked environment
passed 484 tests with 28 skips. Ruff and asset verification passed.
All 2,670 decisions in the final 852 CSV matched the research replay.

## Temporal QRS graph audit

The [graph study](../research/beat_graph.md) adds an optional
`--graph-audit` CSV mode. It recovered 16 of 96 remaining S beats
called V in 852 and 33 across SVDB. The final replay made 47 correct
changes in 972 windows and preserved all 72,635 correct V calls at
100 ms. The 18 separate SVDB IDs and 80 LTSTDB patients had no
changes. Independent improvement remains unconfirmed. The production
pipeline and default CSV are unchanged.

The existing suite passed 512 tests with one Dash warning and the
locked suite passed 484 with 28 skips. Seven additional graph tests
passed separately in both environments. Ruff, deployment asset checks
and CSV replay of 2,670 decisions in 852 passed.

## Patient percentiles and graph attention

The optional `--attention-audit` CSV mode recovered eight of the 80
remaining S beats called V in SVDB 852. In 1,058 windows, including
development, the revised gate corrected 77 errors across 13 groups and
preserved all 73,246 correct V calls at 100 ms. One of 18 historical
SVDB test groups and one of 80 LTSTDB patients benefited on replay.
The second LTSTDB intervals had no changes. The
[study](../research/percentile_gat.md) details the limits of patient
generalization. The production pipeline remains unchanged.

The full suite passed 526 tests with one Dash warning. The locked
environment passed 498 with 28 skips. Ruff, deployment asset verification
and replay of all 2,670 decisions in the 852 CSV passed.

## Domain alignment and patient prototypes

The optional `--domain-audit` CSV mode recovered eight of 72 residual
S beats called V in SVDB 852. In 1,144 windows, including development,
the final replay recovered 51 S and preserved 74,034 true V calls at
100 ms. Two of 18 historical SVDB test groups and three of 80 LTSTDB
patients benefited. The third LTSTDB intervals had no changes. The
[study](../research/domain_graph.md) records the historical rule changes
and the limits of generalization. Production assets remain unchanged.

The full suite passed 534 tests with one Dash warning and the locked
suite passed 506 with 28 skips. After the final transfer safeguard,
all 22 graph tests passed again in each environment. Ruff, deployment
asset verification and replay of the 2,670 decisions in 852 passed.

## Masked ECG encoding and LOPO validation

The [encoder study](../research/encoder_lopo.md) adds an optional
`--encoder-audit` CSV mode. A compact encoder learned from 51,339
unlabeled detections in MIT-BIH DS1. The patient-exclusive evaluation
scored 28,033 candidates across 155 nonempty folds. The locked rule
abstained on every candidate. A retrospective rule flagged four of
the 64 remaining S errors in 852 and three elsewhere. It subsequently
flagged two true S in one additional Long-Term AF interval. These are
review proposals only. Production assets remain unchanged.

The prior suite passed 534 tests with one Dash warning and the locked
environment passed 506 with 28 skips. Seven additional encoder tests
passed separately in both environments. Ruff, deployment asset checks
and CSV replay of 2,670 decisions and 88 candidate scores in 852 passed.

## Multiscale ECG Transformer and patient calibration

The [offline study](../research/multiscale_transformer.md) adds an
automatic research CSV and paired evaluation for 1,244 windows. The
revised rule recovered the four previously flagged S beats in SVDB
852, leaving 60 S called V. It preserved N, F and V recall in this
replay. It made no changes in 374 windows scored after the revision.
The production classifier remains unchanged.

The full suite passed 547 tests with one Dash warning and the locked
environment passed 518 with 29 skips. After adding a paired bootstrap
check, all seven targeted tests passed with Torch, and six passed with
one skip in the locked environment. Ruff, production asset verification
and replay of all 2,670 positions and decisions in 852 passed.

## Cross-patient retrieval and domain calibration

The [retrieval study](../research/cross_patient_retrieval.md) adds an
offline CSV with two review rankings. The revised rule corrected four
more S in 852, leaving 56 S called V. This was retrospective. It made
no automatic changes in 18 other SVDB test groups or 80 LTSTDB groups.
At ten reviews per group the patient-held-out mixture retrieved 21 S
in SVDB compared with 15 for the incoming score. Production is unchanged.

All 556 tests passed with one Dash warning. The locked environment
passed 527 tests with 29 skips. Ruff, production asset checks and replay
of 2,670 positions and 84 adaptive scores in 852 passed.

## Morphology retrieval and patient risk control

The [recalibration study](../research/morphology_risk.md) adds an
offline audit with query-specific donor prototypes. In 852 the revised
rule reduced S called V from 56 to 53. SVDB test Brier score fell from
0.1663 to 0.0979. The original patient threshold left three incorrect
N changes in 852. We kept both the original and revised results. The
revised decisions were unchanged across 104 further windows. No
production assets changed.

The full suite passed 564 tests with one Dash warning. The locked
suite passed 535 with 29 skips. Ruff and production asset checks
passed. CSV replay matched the 2,670 positions and prior decisions
plus all 80 scores, margins, ranks, flags and final decisions in 852.

## Patient-invariant metric learning and temporal voting

The [temporal voting study](../research/patient_metric_voting.md)
adds patient-held-out LTSTDB calibration with four folds. The frozen
rule corrected 31 S there. Thirty came from one patient. After removing
that patient from every role and refitting, ECE still fell from 0.0957
to 0.0731 and one correction remained. The revised rule reduced errors
from 53 to 50 in SVDB 852 retrospectively. The extra 100 intervals had
no eligible S. Production assets remain unchanged.

The full suite passed 572 tests with one Dash warning. The locked
suite passed 543 with 29 skips. After adding the sensitivity check,
all nine targeted tests passed in both environments. Ruff, production
asset verification and CSV replay of 2,670 positions and 77 candidate
rows for 852 passed.

## Patient-balanced residual S recovery

The [DRO study](../research/patient_balanced_dro.md) adds a separate
research audit with patient-balanced prototypes and leave-one-patient-out
calibration. Across the two most recent layers, historical coverage
grew from two to five patients. The share from s3077 fell from 30/31
to 38/51. Removing s3077 and refitting upstream LTSTDB calibration
retained two new recoveries in s3073. SVDB 852 moved from 50 errors
to 49 retrospectively. The 70 reserved hours were from returning
patients and showed no additional recoveries. Validation on new
patients remains open. Production assets remain unchanged.

The full suite passed 578 tests with one Dash warning. The locked
suite passed 549 and skipped 29. All six dedicated tests passed in
both environments, including the final bootstrap check. Ruff and
deployment asset verification passed. CSV replay matched all 2,670
positions and the scores and decisions for all 74 candidates.

## Multi-view morphology and uncertainty

The [multi-view study](../research/multi_view_morphology.md) expanded
coverage from 14 to 46 held groups with eligible S errors. It scored
70,000 extra candidates. The revised rule corrected nine beats in
three of 222 held groups. Seven corrections were outside s3077.
SVDB 852 fell from 49 errors to 46 in a separate retrospective analysis.
The archive had no measured N, V or F regression at either tolerance.
No new patients confirmed the revision. The production assets remain
unchanged. Direct CSV replay matched 2,670 positions and 93 candidate
rows in 852.

The full suite passed 585 tests with one Dash warning. The locked
suite passed 556 with 29 skips. All seven targeted tests passed in
both environments. Ruff and deployment asset verification passed.

## Temporal calibration and patient coverage

The [temporal contrastive study](../research/temporal_contrastive_risk.md)
reduced S beats called V in SVDB 852 from 46 to 40 retrospectively.
The two latest layers together helped six distinct held patients.
No other held SVDB patient received an additional correction. The
188 minutes of new intervals came from six returning patients, with
no eligible S errors. New patient validation remains open. Production
assets are unchanged.

The full suite passed 592 tests with one Dash warning. The locked
suite passed 563 with 29 skips. All seven dedicated tests passed in
both environments. Ruff, deployment asset verification and CSV replay
of 2,670 positions and 90 remaining candidates in 852 passed.

## Hierarchical calibration and abstention

The [external validation study](../research/hierarchical_abstention.md)
recovered ten S across three previously held patients in historical
replay. Eight were in s3077. Automatic correction abstained in 852,
leaving 40 errors. All five review proposals matched S in the
reference. No human review was performed. The new external sample
had 695 S called V in 25 of 37 distinct waveforms. None passed all
gates. N, V and F showed no measured regression. Production remains
unchanged. Independent replication of active corrections is still open.

The full suite passed 599 tests with one Dash warning. The locked
suite passed 570 with 29 skips. All seven dedicated tests passed in
both environments. The repeated fit, 852 CSV replay, Ruff and asset
verification passed.

## Selective experts and review coverage

The [selective expert study](../research/selective_experts.md) reduced
S called V in SVDB 852 from 40 to 36 through a retrospective recurrence
rule. Eight further corrections came from two previously held patients.
Of 38 new eligible signals, 16 had S called V. Automatic decisions
abstained on all fresh candidates. At equal review cost the priority
queue covered 12 affected records versus 11 by probability ranking.
No production assets changed.

The full suites passed 606 tests with one Dash warning and 577 tests
with 29 skips in the locked environment. All seven dedicated tests
passed in both environments. Ruff, asset verification, replay of all
2,670 positions and 84 candidates in 852, and verification of all
120 new source files passed.

## Class calibration, morphology memory and counterfactual costs

The [memory study](../research/class_conditional_memory.md) kept
production unchanged. The primary rule leaves 36 errors in SVDB 852.
A separate retrospective override would leave 33 despite a negative
estimated saving. The first cost rule made four incorrect changes on
40 new records. The revision eliminated those errors in replay, with
one S recovery. The independent 30-record follow-up had three S called
V. No automatic changes passed there.

The full suites passed 614 tests with one Dash warning and 585 tests
with 29 skips in the locked environment. The final nine dedicated
tests passed in both environments after adding the follow-up checks.
Ruff, production asset verification, all 210 new source file hashes,
and direct replay of 2,670 positions and 80 candidates in 852 passed.

## Patient-specific prevalence and prototype verification

The [label shift study](../research/label_shift_bayes.md) retained the
production model. All three 852 conflicts matched native S annotations.
The mean estimated cost disadvantage fell from 3.14 to 1.77. Automated
errors stayed at 36 and a reference-assisted replay left 33. The
combined rule recovered five S beats in two historical LTSTDB patients.
The same prototype gate with static scores recovered seven. Neither
rule caused a wrong change in that cohort. All 33 fresh MGH/MF records
and 18 ST Change controls had zero automatic changes. One MGH/MF record
with bare lead names was evaluated separately.

Full runs passed 622 tests with one Dash warning and 593 tests with
29 skips in the locked environment. The seven final focused tests
passed in both environments. Ruff, production asset verification,
153 external input checksums and direct replay of 2,670 positions
and 80 prior S scores in 852 passed.

## Reliability-weighted fusion with independent prototypes

The [research study](../research/reliability_fusion.md) automatically
recovered the three known SVDB 852 conflicts, leaving 33 S called V.
Historical held errors fell from 430 to 428 on two additional patients.
The second MGH/MF sample gained three S beats on two patients. The
new SDDB intervals and four single-channel MGH/MF records had zero
primary changes. A separate post hoc route recovered two S beats in
mgh237 and made no changes on ten single-channel ST Change controls.
Production remains unchanged.

Full test runs passed 629 tests with one Dash warning and 600 tests
with 29 skips in the locked environment. The final eight focused tests
passed in both environments. Ruff, production asset verification and
78 input hashes passed. CSV replay matched the three selected positions
among 2,670 detections in 852 and two among 6,507 detections in mgh237.

## Cross-patient alignment and single-lead validation

The [alignment study](../research/cross_patient_alignment.md) reduced
S called V from 33 to 31 in SVDB 852, 427 to 424 on 222 historical held
groups and 281 to 280 on four single-lead MGH/MF records. Of 40 new
Icentia patients, two benefited from three correct changes. The first
52 Icentia patients informed a separate agreement route that added
no further gains on confirmation. Eleven of 92 recordings had sparse
peak detection. Clipping increased both matches and unmatched peaks
in a separate sensitivity check. Production remains unchanged.

Full test runs passed 636 tests with one Dash warning and 607 tests
with 29 skips in the locked environment. The final eight focused tests
passed in both environments. Ruff, production asset verification and
276 Icentia waveform, header and annotation hashes passed. CSV replay
matched 2,670 positions in 852 and 6,507 positions in mgh237.

## Single-lead recovery and S detection

The [single-lead study](../research/robust_single_lead.md) evaluated
92 earlier and 112 new Icentia patients. The targeted policy added
one correct S in 80 consecutive patients and 53 correct S with two
errors in 32 S-enriched patients. Four new patients benefited. N and V
metrics stayed fixed for each patient. A separate detector setting
recovered 30,502 more classifiable peak locations while leaving most
new labels unresolved. F sensitivity remains unproven. Production
is unchanged.

The existing suites passed 639 tests with one Dash warning and
610 tests with 29 skips in the locked environment. The nine new
tests passed separately in both environments. Ruff, production
asset verification and 612 Icentia input hashes passed. CSV replay
matched all 18 retained decisions on p00178, including 17 S calls.

## Classifying recovered single-lead events

The [recovered beat study](../research/recovered_beat_classification.md)
calibrated separate S and N scores on surrogate patients. The first
independent test showed two individual S precision losses. After
adding RR consistency checks, a further seven patients supplied
23 correct S and 2,414 correct N additions with no additional scorable
errors. One S and 218 N calls lacked usable class labels. S recall
rose from 50.12% to 51.56% and precision from 97.81% to 97.87%.
Two patients benefited and neither received their first correct S.
V recall stayed at zero. Production remains unchanged.

The prior suites passed 648 tests with one Dash warning and 619
tests with 29 skips in the locked environment. The ten new tests
passed separately in both environments. Ruff and production asset
checks passed. CSV audits matched all 5,086 decisions on p00422
for the initial rule and 6,142 on p00983 for the follow-up.

## Single-lead ventricular recovery

The [ventricular recovery study](../research/ventricular_recovery.md)
combines morphology checks, patient-balanced training and separate
S and V calibration. On five previously unused patients with severe
detection failures, V recall rose from zero to 26.98% at 96.67%
precision. S coverage rose from two patients to three with 23/23
correct. N metrics were unchanged. One previously missed N was
called V. One V call was unscored. Of 58 recovered V, 55 came from
one patient. F sensitivity remains unverified. Production is unchanged.

The prior suites passed 658 tests with one Dash warning and 629
with 29 skips in the locked environment. All 12 new tests passed
separately in both environments. Ruff and asset checks passed.

## Patient alignment and adaptive prototype retrieval

The [recovery study](../research/patient_invariant_recovery.md)
added conditional alignment, patient-class Group DRO and prototype
matching across five distinct training donors per class. Across
51 new patients from two enriched failure screens the unchanged
V rule added 16 correct V, four unscored calls and no scored errors.
V coverage rose from 12 to 16 of 39 patients with V. In the 11-patient
confirmation the final S rule added two correct S and no errors.
S coverage remained 10/11. N and F metrics were unchanged. The four
INCART controls had zero correct F under both rules. Production is unchanged.

The prior suites passed 670 tests with one Dash warning and 641
with 29 skips in the locked environment. The 17 new tests passed
separately in both environments. Ruff and asset verification passed.
Both CSV audit modes reproduced the cached timelines on p02260.

## Multiscale ventricular detection and RR consensus

The [recovery study](../research/multiscale_ventricular_recovery.md)
recovered 1,450/1,450 V on the development target p02833, with
one N to V error and 625 unscored V calls. No independent patient
activated the same sustained alternation route. In the 21 additional
detector failures tested after the final rule was fixed, V recall
rose from 11.08% to 16.89% and precision from 84.00% to 88.89%.
Coverage remained 6/20 for V and 4/10 for S. S precision remained
9.06%. N and F metrics were unchanged. The INCART controls had
zero correct F. Production remains unchanged.

The prior suites passed 687 tests with a Dash warning and 658 with
29 skips in the locked environment. The 18 new tests passed separately
in both environments. Ruff and asset checks passed. Both CSV audit
variants reproduced every cached timeline decision on p02833.

## Pre-QRS screening and patient-specific rhythm

The [offline study](../research/pre_qrs_rhythm.md) withdrew all
162 scored false S calls in p03956 to X and also withdrew 20
unscored calls. Development S precision rose from 83.70% to
86.83% with 51 more true S and two newly covered patients.
The first 22 independent detector failures yielded five more true
S and four fewer errors. Precision rose from 94.73% to 95.29%.
The additional 23 failures showed no change. S patient coverage
remained 12/12 and 6/8 respectively. N, V and F columns were
unchanged. The INCART controls had no correct F. Production
remains unchanged.

The prior suite passed 705 tests with a Dash warning and 676 with
29 skips in the locked environment. The 28 new tests passed
separately in both. Ruff and asset checks passed. The raw CSV
audit reproduced all decisions for p03956 and p05267.

## Local rhythm and beat-level template validation

The [local study](../research/local_rhythm.md) withheld 37 of 118
false S in p02571 and preserved 91 true S. In the 18 independent
detector failures, S precision rose from 70.27% to 72.50% and recall
from 41.94% to 46.77%. Coverage rose from 15 to 16 patients. One
patient supplied two of three gains. Both paired gain intervals
included zero. No independent S withdrawals occurred. N, V and F
predictions were unchanged. The controls still had zero correct F.
Production remains unchanged.

The prior suite passed 733 tests with one Dash warning and 704
with 29 skips in the locked environment. All 29 new tests passed
separately in both. Ruff and asset checks passed. CSV replays
matched the cached decisions in p02571, p05711 and p05182.

## Adaptive coupling and patient-specific pre-QRS clusters

The [study](../research/adaptive_coupling.md) moved 17 of 81 scored
false S in p02571 to X, retaining all 91 correct S. In the independent
screens, 20 and 14 detector failures had 44 and 17 fewer false S
respectively. All gains came from three S-negative records. Pooled
precision rose from 55.54% to 58.33% with all 707 correct S retained.
The timing-only ablation performed better. N, V and F outputs were
unchanged. INCART controls still had no correct F. Production is unchanged.

The prior suite passed 762 tests with a Dash warning. In the locked
run 754 passed, 29 skipped and two new tests ran before the report
existed. All 26 new tests then passed in both environments with the
archives present. Ruff, export verification and both CSV replays
passed. Separate reference matching reproduced all 34 independent
matrices and the seven changed development records.

## Adaptive rhythm and mixed N/S validation

The [research rule](../research/adaptive_rhythm.md) reduced p02571
false S from 64 to 55 while keeping 91 correct S. In 285 development
participants it withdrew 236 false S with no loss of correct S.
On 21 new mixed N/S patients selected from two screens of 260,
no predictions changed. All 156 false S remained. N, V and F
predictions were unchanged. No model or mobile asset was updated.

All 162 tests from the recovery and rhythm studies passed. Ruff,
format checks, asset verification and raw CSV replay on p02571 and
p07177 passed. Rematching reproduced all 36 audited timelines.

## Local rhythm segments and temporal contrast

The [offline study](../research/local_rhythm_contrast.md) reduced false
S from 55 to 50 in p02571 and from 120 to 104 in p08330. It kept all
173 true S calls. Among 18 eligible new patients, no labels changed.
All 162 false S remained. N, V and F predictions were unchanged.
The product remains unchanged.

All 186 recovery and rhythm tests passed in the locked environment.
The global run passed 162 earlier and 24 new tests with a Dash
deprecation warning. Ruff, formatting, model verification, both raw
CSV replays and the 23 independent timeline checks passed.

## Adaptive S-to-N correction

The [guarded research policy](../research/adaptive_expansion.md)
corrected 85 false S across p02571, p08330 and p09392. All 173
correct S remained. The initial rule lost eight S on p09770.
A recurrence guard prevented the loss on replay. Among 14 newly
eligible participants, no calls passed candidate selection and
all 331 false S remained. No production assets changed.

All 218 recovery and rhythm tests, Ruff, formatting, asset verification
and four raw single-lead replays passed.

## High-variability rhythm modeling

The [offline study](../research/high_variability_rhythm.md) corrected 257
of 311 N-to-S errors on p10915 and p10602. The frozen rule made 360
confirmed corrections and four unscored switches on three of 34 new
patients. None of the 11 new patients with S received corrections.
S and V recall stayed unchanged and N recall improved. Generalization
to mixed rhythms remains unverified. Production assets are unchanged.

The Python suites passed 896 distinct tests across environments.
The base environment passed 832 existing tests, 13 Streamlit tests
and 22 new tests. All 29 optional Torch tests skipped in the base
environment passed separately with CPU Torch. That run emitted a Dash
plugin deprecation warning. Formatting, lint and deployment asset
verification passed.

## Rhythm regimes and episode-level decisions

PARTIALLY VERIFIED. The [guarded research policy](../research/rhythm_regimes.md)
corrected 29 N-to-S errors across 12 mixed development patients.
All 47 additional development corrections remained when excluding
p03991. No changes occurred on the first 18 new patients. On the
second 21 patients one correction was automatic, one was retained
for review and no scored N, S or V recall declined. Removing the
sole beneficiary removed the independent gain. F performance and
broader transfer remain unresolved. Deployment assets are unchanged.

## Ventricular verification of residual S calls

PARTIALLY VERIFIED. [Patient-specific QRS verification](../research/ventricular_verification.md)
recovered the ten V-to-S errors in p00705 and 22 in three other
development patients. No scored N or S was lost under the frozen
limits. Two independent screens yielded 28 eligible patients and four
V-to-S errors. None passed verification. No independent gain was
demonstrated. F remains unverified. Deployment assets are unchanged.

## Low-amplitude verification and cross-patient morphology

PARTIALLY VERIFIED. The [expanded QRS templates](../research/low_amplitude_verification.md)
corrected all four prior V-to-S errors and four others on 461
development patients. No N or S was lost under the frozen limits.
None of four new errors was corrected automatically in 26 eligible
patients. Two were flagged in a subsequent disagreement audit.
F remains unverified. The deployed classifier is unchanged.

## Adaptive retrieval and patient-level calibration

PARTIALLY VERIFIED. [Adaptive fusion](../research/adaptive_retrieval_fusion.md)
corrected seven V-to-S errors in five development patients, including
all four previous evaluation errors. No scored N or S was lost.
On 14 newly eligible patients there were no changes. All seven
V-to-S errors in p09482 failed the entry criteria. F remains
unverified. Deployment and mobile assets are unchanged.

## Adaptive candidate gating and morphology consensus

PARTIALLY VERIFIED. [Morphology consensus](../research/morphology_consensus.md)
corrected all seven V-to-S errors in the design case p09482 and
five more in two other development patients. No scored N or S was
lost. The number of development patients with a correctly detected V
rose from 170 to 172. On 22 new eligible patients the only V-to-S
error remained in p06042. Independent coverage was unchanged.
F remains unverified. Deployment and mobile assets are unchanged.

## Isolated beats and multi-scale morphology verification

PARTIALLY VERIFIED. [Isolated beat verification](../research/isolated_beat_verification.md)
corrected the V-to-S error on p06042 and 18 of 39 on p04608.
Across 523 development patients, all 27 changes matched confirmed
V at both tolerances. No N or S was lost. All 23 independent
eligible s00 patients retained identical predictions. There was no
V-to-S error to recover in that sample. A separate non-sparse
experiment recovered two V in p10432 and changed one unscored
call in p01773. Patient coverage did not increase. F remains unverified.
The deployed model and mobile assets are unchanged.

## Patient-adaptive pauses and low-amplitude verification

PARTIALLY VERIFIED. [Adaptive pause verification](../research/patient_adaptive_pauses.md)
corrected eight of 21 V-to-S errors in p04608 and seven of 12
previous native errors. Those cases are now development data.
On 24 held-out native patients it recovered four V across three
patients. The 27 independent sparse recordings had no changes.
No scored N or S was lost, and the number of patients with a
correct V was unchanged. F remains unverified. The deployed model
and mobile assets are unchanged.

## Intermediate amplitudes and beat context

PARTIALLY VERIFIED. [Beat context and morphology](../research/beat_context_morphology.md)
corrected 43 of 62 V-to-S errors in p07991, ten of 12 in p06487
and eight of 13 in p04608. These are development results. Among
36 independent native and 20 independent sparse patients only one
V was recovered, in p07897. No N or S was lost, patient coverage
was unchanged and F remains unverified. Production assets remain
unchanged.

## Cross-patient waveform transfer

RESEARCH ONLY. The [stricter ventricular rule](../research/cross_patient_waveform_transfer.md)
corrected 46 of 57 errors in p09355, 16 of 17 in p00802 and
five of 19 in p07991. All three informed development. The initial
rule lost one S on 66 independent patients. The strict arm avoided
that loss but corrected zero of 33 errors. In a separate 36-patient
confirmation it corrected zero of 392 errors and changed one
unscored call. F remains unverified. Production assets are unchanged.

## Rhythm-conditioned ventricular detection

RESEARCH ONLY. The [revised rule](../research/rhythm_conditioned_ventricular_detection.md)
corrected 69 of 210 errors in p08868, 20 of 67 in p08600 and
34 of 60 in p00267. All three informed development. Additional
checks prevented 12 incorrect S-to-V changes retrospectively.
On the final 24 independent patients no prediction changed and
all 28 V-to-S errors remained. F was unverified. Production and
mobile assets remain unchanged.

## Adaptive ventricular candidates and uncertainty gating

RESEARCH ONLY. The [four-view verifier](../research/adaptive_ventricular_candidates.md)
corrected 52 of 233 V-to-S errors in p01103 and 15 of 21 in p07389.
Both informed design. A revised threshold retained 16 recoveries on
the first 60 patients in retrospective replay. In 32 further patients
the number with eligible V errors rose from one to three. No prediction
changed and all 91 errors remained. N, S and V metrics were unchanged
in confirmation. F was unverified. Production assets remain unchanged.

## Continuous morphology scoring and prototype retrieval

RESEARCH ONLY. The [continuous verifier](../research/continuous_morphology_retrieval.md)
corrected 25 of 36 errors in p06187, 11 of 33 in p01278 and 14 of
19 in p08734. All three informed design. The first 64 new patients
had 74 V-to-S errors. All were scored and none were corrected. Adding
two routes recovered 14 retrospectively. In the 36-patient replication
all 11 errors remained. N, S and V were unchanged there. F was
unverified. Production assets are unchanged.

## Polarity-invariant morphology and cross-patient prototypes

RESEARCH ONLY. [Polarity-invariant retrieval](../research/polarity_invariant_prototypes.md)
corrected 25 of 56 V-to-S errors in p02307 and all seven in p06695.
Both patients informed calibration. The frozen model recovered one of
19 errors in 40 independent patients. A further 20 had no residual
V-to-S errors and no changes. Across both groups N, S and V precision
and recall showed no decline. F was unverified. Leaving each patient
out of calibration in development exposed a loss of one true S.
Production and mobile assets are unchanged.

## Hierarchical calibration and multiple local prototypes

RESEARCH ONLY. [Patient-specific matching](../research/hierarchical_morphology.md)
corrected 16 of 31 errors on p02307, four of seven on p10356 and three
of five on p00264. The same 30 development recoveries across six
patients survived all single-patient calibration exclusions. On 54
independent patients the model made no changes and all 56 errors
remained. No N, S or V metric declined. F had no references.
Production and mobile assets are unchanged.

## Short-pause ventricular verification

RESEARCH ONLY. [Local RR modeling and waveform alignment](../research/short_pause_ventricular.md)
corrected 19 of 22 V-to-S errors on p00980, four of nine on p02249
and all eight on p09782. Reference gaps precluded separate pause
verification in p00980. On 62 independent patients one of 25 errors
was recovered with no observed loss in N, S or V. The second sample
had zero changes. F was unverified. Deployment assets are unchanged.

## Non-compensatory ventricular timing

RESEARCH ONLY. [Multi-beat tracking and local calibration](../research/non_compensatory_ventricular.md)
corrected all eight residual V-to-S errors on p09497, five on p03151
and four on p02993. These three patients informed design. The policy
recovered 23 V in seven development patients overall. Across two
independent samples of 41 and 24 patients, all 46 errors remained.
N, S and V metrics were unchanged in both samples. No F references
were available. Production and mobile assets remain unchanged.

## Cycle length and morphology transfer

RESEARCH ONLY. [Cycle-conditioned scoring](../research/cycle_length_disentanglement.md)
corrected 14 of 14 V-to-S errors in p07416, eight of ten in p07203
and all six in p03786. These patients informed design. The verifier
recovered 35 V across seven development patients. It made no changes
on 60 independent patients. All 15 target errors remained. N, S and V
metrics were unchanged in both independent samples. F had no references.
The deployment assets remain unchanged.

## Artifact-aware ventricular detection

RESEARCH ONLY. [Multi-stage verification](../research/artifact_ventricular_detection.md)
recovered 10 of 127 targeted V misses on the 60 former CLD test patients
used for design. V false positives fell from 6,624 to 2,746 at ±100 ms.
On 32 independent patients the revised model recovered three V in one
patient and reduced false positives from 491 to 488. N and S metrics
were unchanged. No F references were available. Deployment is unchanged.

## Low-amplitude QRS recovery

RESEARCH ONLY. [Patient-balanced recovery](../research/low_amplitude_qrs_recovery.md)
recovered four of 117 target V misses. Excluding p04558 throughout, two
independent samples of 48 and 24 patients gained seven and two V respectively.
At ±100 ms pooled V recall rose from 471/531 to 480/531. False V stayed
at 2,589. N and S were unchanged. F had no references. Six of nine
recoveries came from p01313. Deployment assets are unchanged.

## Patient-adaptive normal morphology

RESEARCH ONLY. [V verification](../research/patient_normal_morphology.md)
reduced false V from 1,519 to 138 on the design patient p03890. It
restored 1,085 N calls and abstained on 296 scored detections. In 64
independent patients the unchanged suppression rule reduced false V
from 654 to 631 at ±100 ms and retained 1,113 correct V. All 23 became X.
N and S metrics were unchanged with restricted N restoration. No F
references were available. The deployment artifacts are unchanged.

## Cross-patient normal templates and P-wave verification

RESEARCH ONLY. [Selective reclassification](../research/normal_template_retrieval.md)
reduced false V from 138 to 18 on p03890 and from 568 to 500 on 40
independent patients at ±100 ms. V recall held at 215/245 on the latter.
Fourteen unclassified beats across six patients became correct N.
No independent X became S. Deployment artifacts remain unchanged.

## Supraventricular review queue

RESEARCH ONLY. [Offline review](../research/s_review.md) flagged 142 of
612 false S calls in two historical CLD samples at ±100 ms, plus one
correct and 28 unscored S calls. The strict cutoff flagged none. NPR
target replay remains pending. Deployment assets are unchanged.

## Targeted S error analysis

The [two NPR target segments](../research/s_review.md#what-the-two-target-records-establish)
have at least 249 N matches among 265 false S calls under either tolerance.
A confirmed-N ranking captured fewer historical false S at equal workload.
Keep the original research queue. Individual target peaks still require replay.

## S review priorities

RESEARCH ONLY. The [context rule](../research/s_context_review.md) left
all 171 historical review priorities unchanged. In rotating patient groups,
the first tier kept only 2,206 of 3,719 queued false S calls at ±100 ms.
The original queue and all deployment assets remain unchanged.

## Concentration of deferred S errors

All 1,102 deferred errors on p03288 and p02862 matched N at both tolerances.
The [case audit](../research/s_context_cases.md) found that density selected
errors from only 12 other development patients versus 35 by score at equal
workload. Review order and production behavior remain unchanged.

## Pre-QRS case comparison

The [archived patient comparison](../research/s_pre_qrs.md) found little
separation by pre-QRS residual. A checksum-verified replay is ready for
1,102 N matches and 61 correct S calls across five recordings. The raw
signals were unavailable, so no beat-level result is claimed.

## RR and QRS evidence for S review

The [patient-grouped comparison](../research/s_rr_qrs.md) evaluated four
feature sets on 650 development and 41 historical patients. At equal
workload, RR plus QRS flagged 765 development errors versus 778 for RR
alone, and 250 versus 255 historical errors. No change to deployment
or review order.

## S review thresholds by RR variability

[Adaptive RR thresholds](../research/s_rhythm_cutoff.md) retained 99.62%
of correct S calls overall. Nine patients and one fold fell below 99%.
At 577 slots, fixed ranking found 375 errors versus 355 with adaptation.
The original queue and production predictions remain unchanged.
