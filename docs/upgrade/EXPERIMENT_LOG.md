# Experiment index
The [audit](BASELINE_AUDIT.md) records the first environment. Research ran with Python 3.12.10, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, WFDB 5.16.0 and PyTorch 2.15.0+cpu. Data manifests are in configs. Seed 42 and settings are in [baseline.json](../../configs/baseline.json). All reports are retrospective.

| Command module | Evidence | Outcome |
|---|---|---|
| scripts.train and scripts.export_model | [Rebuild manifests](../research/results/rebuilds.json) | Same compact SHA across the original and clean locked environments. Fixed 100 rounds produced 249,978 bytes, larger than the deployed artifact. |
| scripts.evaluate | [A](../research/results/A.json), [B](../research/results/B.json), [D](../research/results/D.json) | Historical matrix reproduced. Record 860 retained. |
| scripts.grouped | [C](../research/results/C.json) | Fresh inner patients per outer partition. |
| scripts.classical | [Models](../research/results/classical.json), [errors](../research/results/errors.json) | No replacement. The diagnostic stage initially ran before OOF was ready. It was resumed from saved predictions and model metrics. |
| scripts.robustness and scripts.sample_audit | [DSP](../research/results/dsp.json), [noise](../research/results/noise.json), [short clips](../research/results/short.json) | Rolling RMS rejected. |
| scripts.quality | [Initial](../research/results/quality-initial.json), [revised](../research/results/quality.json) | Initial test missed all stress inputs. The first-derivative revision also flagged a smooth sinusoid. Revised scoring uses curvature and baseline drift. |
| scripts.importance and scripts.calibrate | [Effects](../research/results/importance.json), [calibration](../research/results/calibration.json) | Additivity checked. Temperature scaling rejected. |
| scripts.deep and scripts.deep_compare | [Comparison](../research/classical_vs_deep_learning.md), [CNN losses](../research/deep_learning_ablation.md) | Three CPU epochs per run, one development fold. |
| scripts.edge and scripts.benchmark | [ONNX](../research/results/edge.json), [desktop](../research/results/benchmark.json) | FP32 parity on labels, dynamic INT8 rejected. |
| scripts.stream | [Replay](../research/results/stream.json) | No sensor validation. |

Model rebuild manifests describe working checkouts. The earlier run preceded the commit of its training wrapper. The second commit identifies the implemented wrapper with uncommitted documentation and sample auditing. Historical notebooks and reports retain original output. New reports supersede any older language about unseen DS2 subjects, nested estimates or EC57 compliance.

## N/S specialist follow-up

[Experiment report](../research/s_specialist.md) and [paired results](../research/results/s-paired.json). Development improvements failed to generalize consistently. One setting improved SVDB while reducing strict MIT-BIH S F1. The bounded variants reduced both S and N F1 in the independent INCART comparison. Retain the original HGB for production.

## Pre-QRS morphology and CNN with RR

[Design, ablations and independent test](../research/p_hybrid.md). Compared six neural training configurations across four patient folds and two tree controls. INCART now contributes development patients. Held EDB aside for testing. The [frozen ensemble](../research/results/p-frozen.json) improved pooled S F1 in development and on EDB, with a larger effect on matched beats than on full counts. The [patient audit](../research/results/p-paired.json) shows that the EDB gain came with lower full N precision. Most of the net increase in unmatched detections assigned to N came from e0305. No EDB patients were dropped. No production change.

Both secondary tree models met the pooled checks on EDB. RR alone had the highest full S F1 at 0.0799. RR with shape features had fewer patients with reduced full N F1 (2 of 79 versus 16 of 79). Full S precision stayed below 0.05 for all models. Neither secondary result authorizes a production change.

## Post-detection confirmation

[Experiment and full protocol](../research/r_confirmation.md). Fit timing, template and waveform verifiers on the DS1 and INCART partitions. Locked S-only and broader rules in `e95fcc8`. The new MIT-BIH long-term test covered 147.45 hours. S-only removed 620 false detections and raised S precision from 1.712% to 1.733%. The broader rule removed 22,645 false detections and one real V beat, failing the no-loss requirement. The main residual error was confusion of real N beats with S, concentrated in 14149. No cases were excluded and no thresholds were revised after scoring.

## Patient-adaptive N/S classification

[Protocol and results](../research/ns_rhythm.md). Froze six policies in `6754250`. Selecting a three-model agreement rule inside the development folds raised full S precision from 33.089% to 39.158% with one true S lost. Strict DS2 improved by four N corrections. SVDB lost four S and European ST-T lost one. Long-term N precision fell. The fixed conservative control corrected 3,161 N beats across the retrospective sets, preserved pooled N and V metrics and lost no S. It left DS2 unchanged and reduced N precision and F1 on long-term record 15814. No thresholds were changed after replay. No production changes.

## Five-class screening of retained S calls

[Study and reproduction](../research/vf_guard.md). Locked the primary rule, alternate policies and external cohort in `a40b3dc`. On 12 new Long Term AF records the primary rule corrected 1,217 N beats with no S lost. Across the four prior cohorts it corrected 9,993 N beats and moved four unmatched detections to N. No N or V metric declined in the pooled or per-unit comparisons. Strict DS2 was unchanged. The unscreened agreement model performed better on the new cohort but failed the earlier safety checks. Direct F recognition remains weak. No post-test tuning or deployment change.

## QRS morphology and hard negatives for F

[Protocol and results](../research/fusion.md). Locked the geometric mean of two QRS specialists and the secondary S rule in `a06ee23`. F1 improved on strict DS2, SVDB and EDB but fell from 38.62% to 11.90% on LTDB. The negative control had 40 false flags. The extra S rule corrected only matched N across all five retrospective comparisons. The tie correction for a two-beat template left all model scores unchanged. No retuning or production change.

## Patient-held-out 1D CNN and Transformer

[Protocol, comparison and reproduction](../research/vf_sequence.md). Commit `6299e73` froze two Transformer runs, their average and a CNN control after four patient-held-out folds. Hybrid pair errors changed from 82 to 66 on strict DS2, 196 to 156 on European ST-T, 31 to 53 on SVDB and 1,657 to 2,236 on long-term ECG. False F labels rose from 427 to 475 on the AF negative control. The gains were concentrated in patients 213 and e0605. N and S predictions remained identical to the five-class reference. No post-replay tuning or deployment change.

## Contrastive V/F training with hard negatives and patient adaptation

[Protocol and results](../research/vf_contrast.md). Commit `687c686` froze two seeds, three ablations and agreement thresholds after four patient-held-out development folds. Of 54 development patients, 47 supplied training pairs. SVDB errors fell to 28 from 53 for the prior hybrid and 31 for five-class. Long-term ECG errors fell to 1,638 from 2,236 and 1,657 respectively. Both intervals against five-class included zero. Hard-negative mining helped most in the single-seed comparisons. Seed variation on long-term ECG and regressions against the prior hybrid on strict DS2 and European ST-T limit generalization. N and S were unchanged. No post-replay tuning or deployment change.

## Mixture of V/F experts

[Protocol and results](../research/vf_moe.md). Commit `082ca06` froze a two-way gate based on 256 patient-weighted logistic fits. Of 110 development disagreements, 88 had a matched V or F reference. Strict DS2 and European ST-T recovered part of the gap between the contrastive model and the Transformer. SVDB tied the contrastive model. Long-term ECG had five fewer pair errors but seven more F labeled V. The deterministic low-rate guard drove protection on 128 Hz data. The rate-only control beat the mixture on both higher-rate cohorts. No production change.

## Parent F threshold sensitivity

[Patient-separated gate analysis](../research/vf_gate_validation.md). Restricting gate training to other subjects in the held-out expert fold gave 427 V/F errors with the original floor and 440 without. MIT-BIH 223 accounted for all 13 extra errors. Previously examined external data suggested a gain from removing the floor, driven by 213 and e0605. Keep the 0.10 threshold and avoid selecting on the archived cohorts.

## Multi-resolution training and domain generalization

[Study and reproduction](../research/vf_multirate.md). Commit `4877130` froze a V/F verifier with two seeds, resolution consistency, class-conditional source alignment and two ablations. The paired error count changed from 28 to 25 on SVDB and 1,633 to 1,551 on long-term ECG. Record 15814 contributed 74 of the latter 82 net corrections. Strict DS2 rose from 70 to 72 and European ST-T remained at 169. The transfer results varied with source and random seed. Keep the operating point frozen and the deployed model unchanged.

## Test-time adaptation and V/F prototype learning

[Results and reproduction](../research/vf_adapt.md). Commit `156930d` froze one-way prototype recovery. Strict DS2 errors rose from 72 to 73 and European ST-T fell from 169 to 159. Exploratory routing with prototype arbitration in `d7499c3` yielded 67 and 153, compared with 66 and 156 for routing alone. The DS2 gain disappeared without subject 213. All guarded rules retained 25 errors on SVDB and 1,551 on long-term ECG. Unguarded recovery increased the latter to 2,645. N and S decisions remained fixed. Evaluate the simple routing comparator on unused patients before considering deployment.

## Self-supervised pretraining and patient invariance

[Results and reproduction](../research/vf_ssl.md). Commit `f1dc0bf` fixed a selective rule using two binary classifiers and two patient-aligned three-way encoders. Two false F calls on strict DS2 and 92 on European ST-T went to review. Full F F1 changed from 46.00% to 46.15% and 11.95% to 13.02%, respectively. All correct F calls and all N, S and V decisions were retained. No missed F was recovered. Both DS2 referrals came from 105. The 128 Hz guard preserved all prior predictions. Removing it lost 31 correct F on long-term ECG. Alignment reduced patient identification but gave no clear incremental detection benefit.

## Multi-task learning and F recall

[Results and reproduction](../research/f_recall.md). Commit `7eab0e6` fixed a multi-task attention model with asymmetric costs. It recovered nine F on European ST-T but lost one correct N, failing the preservation criterion. Exploratory combination `b02ffaf` recovered 19 F on strict DS2 and two on European ST-T without losing N or changing S or V. The DS2 gains came from the single-task path. Only patients 213 and e0605 benefited. All 128 Hz decisions were protected. Confirm on unused patients before considering deployment.

## Multi-lead fusion and cross-lead attention

[Results and reproduction](../research/multilead.md). Commit `6e240a3` fixed a two-lead rule.
It gained five F in development. Excluding patient 208 from fitting erased the remaining gains.
Equal F sampling per patient lost one N. The primary rule preserved N, S and V but gained no F
in external replay. The seed 42 control gained one F in SDDB 49 and one in LTSTDB s2010, both in
F-enriched samples. Both intervals include zero. Patient dependence remains unresolved.

## Group DRO and morphology clustering

[Results and reproduction](../research/group_dro.md). Commit `799c3ba` fixed a rule trained
with additional SDDB patients. It recovered seven F in development, but lost ten correct N on
European ST-T and four on LTSTDB. The exploratory confirmed rule recovered six F in development
and one F on MIT-BIH 213 with no protected-class losses. Broader support recovered three F on
213 but lost three N in development. No external gain survived removal of the largest contributor.

## Patient-specific prototypes

[Results and reproduction](../research/few_shot.md). Commit `2f9a41d` fixed a five-shot
rule before external scoring. An annotated prefix enabled six extra F on Long-Term ECG
and five on selected later LTSTDB blocks, with two contributors per arm. Correct N, S and V
were preserved. One V previously labeled N became a false F. Both paired intervals included
zero. A 15-review budget retained only three LTSTDB recoveries from one person and none on
Long-Term ECG. Validate recruitment and annotation cost on unused patients before considering
the method for deployment.

## Active learning with a total annotation budget

[Protocol, controls and results](../research/active_learning.md). Commit `aa32cdf`
froze a centroid rule before replay. Its primary 15-review result added one false
F and no correct external F. Separate templates lost correct N on LTSTDB.
Exploratory consensus at five reviews recovered four F on MIT-BIH, three on
European ST-T and six on Long-Term ECG without extra false F. At 15 reviews,
Long-Term ECG gained seven F and three false F. Semi-supervised updating showed
no incremental aggregate gain over verified labels with the same final thresholds.
Evaluate five sequential requests on previously unused patients before deployment.

## Bayesian active learning with deferred review

[Protocol and results](../research/bayesian_review.md). The acquisition threshold
of 0.16 was frozen in `5bddf45`. The primary replay did not recover SVDB F and
lost one N on the remaining LTSTDB arm. Exploratory ranker confirmation found
three F on SVDB 873, with no protected-class losses. Rechecking original F calls
against verified V examples corrected 24 false F in five Long-Term ECG patients.
The final replay used 63 answers there versus 105 for the previous 15-review
control. It recovered six F versus seven. These post hoc checks require validation
on previously unused patients.

## Temporal review of residual F calls

[Study and replication](../research/temporal_review.md). Full sigmoid calibration
compressed N scores and yielded no changes on 40 unused records. The revised
F veto corrected 14 false F across six historical Long-Term ECG patients,
with 11 corrections outside the largest contributor. It corrected another 13
in European ST-T. The separate 16-record confirmation study showed no change
in false alarms and no protected-class decline. These negative-control cohorts
cannot establish F recall. Preserve the existing production model.

## Frozen conformal review on Leipzig

Commit fd73fb9 fixed the calibration before scoring the ten F-positive
patients and 29 separate control prefixes. The primary rule yielded 52.3%
precision and 14.4% recall. It deferred 130 calls, including 19 true F.
Only three of nine eligible patients had complete set coverage. The set
threshold dominated the risk cutoff. The later exploratory recording cap
retained only three true positives. Historical SVDB lost both automatic true
positives. All N, S and V columns were unchanged. See the [full analysis](../research/conformal_review.md)
for patient concentration, negative controls and reproducible commands.

## Hierarchical ensemble and patient-profile calibration

Commit e0ef575 fixed the original selector. After V regressions, d6db930
locked a revision requiring template separation and low disagreement.
Exploratory replays gained one F in Leipzig, one in strict MIT-BIH and five
in Long-Term ECG. One new false F came from review. SVDB was unchanged.
Only the original rule recovered two F in Long-Term ST, both from one patient.
The revision did not transfer to that archive. See the [paired analysis](../research/domain_review.md)
and [per-arm results](../research/results/ha-summary.json).

## Morphology metric and contrastive replay

Commit f9c7a0d fixed the initial patient-balanced metric and 4fedf94
recorded its failed V check. The exploratory policy at a646050 recovered
one F on s3075 and deferred two incorrect F calls on SVDB 804 and 859.
No correct N, S, V or F call was lost by this revision. One-patient
dependence and reuse of the inspected cohorts prevent a generalization
claim. The [paired analysis](../research/metric_replay.md) separates
conditional ranking, direct corrections and new review volume.

## Patient-specific prototypes and class-balanced focal loss

Commit bf01e43 froze six temporal encoders and the mixed queue before
scoring 932,325 detections in SVDB, strict MIT-BIH DS2 and Long-Term ECG.
The 0.90 confidence control produced four false F calls and one unscored Q.
The frozen queue surfaced 2, 6 and 7 true F respectively for confirmation.
The exploratory backlog plus full model surfaced 5, 9 and 6. These are
review opportunities with perfect simulated verification. Automated
recall did not improve. CSV checks reproduced the V-to-F confirmation on
SVDB 803 and N-to-F confirmation on 875 without modifying other decisions.
See the [study and ablations](../research/temporal_fusion.md).

## Patient-specific residuals and adaptive N review

Commit 534c6d8 froze the nested teacher, three students and adaptive
budgets. The primary ranker missed the SVDB N errors. After inspecting
these results, commit 99ccdfc recorded a fallback before the new NSRDB
test. We inventoried all 18 NSRDB records and scored both F-positive
records in full. One of five N errors appeared in the compact queue.
Truncation at the final annotations removed most unmatched detections
without changing this finding. The alternative hard-label student also
found one F. No automatic changes qualified. See the [five-cohort
comparison](../research/residual_student.md) for costs and limitations.

## Morphology changes, adaptive thresholds and disagreement

Commit ff6fab2 fixed the primary and sensitive policies using grouped
development scores. Active versus static found 5 versus 4 SVDB F in 282
requests and 9 versus 10 on strict MIT-BIH in 77. Sensitive found four
SVDB F with teacher scores below 0.50. Neither of the two new SLPDB hits
met this cutoff. All 80 sensitive requests in the AF control were negative.
After inspection we used confirmed F to request additional N neighbours.
All three additional SVDB hits came from 873. The [report](../research/change_review.md)
separates this exploratory result from the frozen comparison.

## Graph propagation, patient adaptation and Bayesian review risk

Commit e27ea26 froze the graph and controls after grouped development.
Graph recovered 18 F beyond the shortlist. Five steps and one step tied.
Raw edges lost one hit on strict MIT-BIH. Removing the risk filter lost
three hits overall with two fewer reviews. Seven of the ten SVDB hits
came from 873. After inspection we capped confirmed F at five per record
and preserved access to earlier referrals. This exploratory policy found
nine SVDB F in five patients with 253 requests versus 339 for extended.
Long-Term ECG lost two hits. See the [paired results](../research/graph_review.md)
for workload, concentration and the perfect-answer assumption.

## Diversity-aware active review and hierarchical patient priors

Commit 8020aff fixed the primary facility-location policy before scoring.
It found 27 F in 439 queries across ten previous records with recoveries,
below graph coverage at 33 in 421 across 14. After error inspection,
daefd8c added a cross-class probe and two budgets before Leipzig scoring.
Outreach found 26 F in Long-Term ECG in 48 requests. At 29 matched
requests this fell to ten versus nine with graph coverage. Removing the
probe lost the third contributing patient. Across the 24 additional
European and Leipzig patients, Outreach gained five hits for five more
requests but reached three fewer patients. The [paired analysis](../research/diverse_review.md)
documents the negative primary result, reuse of earlier cohorts and
component controls. No deployment change qualified.

## Contextual bandits and shared review limits

Commit 529a376 fixed the patient-balanced ridge prior, adaptive exploration
and allocation policy before replay. With 534 requests the primary policy
recovered 78 F across 26 patients or records. Eight records received no
queries without access controls. All 149 received at least two with the
primary policy. After error inspection Economy recovered 84 F across
30 records in 499 requests. The mixed reference recovered 80 across 28
in 534. The 35 saved requests came from SVDB and AF controls. The new
Leipzig recovery depended on allocation at a common cohort budget.
The [full comparison](../research/bandit_review.md) includes equal-length
prefixes and reruns with one patient omitted. No new patients or automatic
classification changes.

## Conservative contextual review and reader errors

Commit 26c57c6 fixed conservative stopping, risk allocation, a randomized
logging mixture and synthetic reader scenarios. The primary policy saved
three SVDB checks at the same 84 F and 30 beneficiaries overall. Removing
the uncertainty margin lost three beneficiaries. Simulated sequential DR
estimated 83.65 F for the primary policy. No real randomized reader log
was available. At 10% misses and 2% false confirmations, a second read
for all proposed F reduced mean additional false F from 7.86 to 0.14,
but true recoveries fell from 71.71 to 41.34. Correlated errors raised
the double-read false count to 3.70. See the [complete comparison](../research/conservative_review.md)
for budget accounting, selective confirmation and limitations.

## Reliability, consensus and adaptive second opinions

Commit 8753ba0 fixed the initial routing policies and assumptions.
In 256 moderate simulations Adaptive reduced false F from 7.86 to 5.95
but lost 0.73 true recoveries and 0.12 beneficiaries on average.
The exploratory two-negative residual audit preserved the beneficiary
sets in both moderate runs. On 512 fresh draws false F fell from 8.19
to 7.88 and true F increased from 71.40 to 71.84 under the 499-read cap.
Incorrect V changes rose slightly. Reversed skills made routing harmful.
[Full report](../research/reviewer_consensus.md) includes the four-negative
variant, paired comparisons, budget use and limitations of simulated audits.

## Simulated temporal changes in reader accuracy

Local commit aba896d fixed the initial experiment. The first detector
alerted in four cohorts under perfect replies. Patient diversity and
negative history screening reduced false alarms. Under an equal mixture
of A-only and B-only sudden degradation, Screened averaged 19.99 false
F versus 24.07 for Residual2, and 3.30 versus 4.08 incorrect V changes.
When only B deteriorated, Residual2 had fewer errors. With stable moderate
errors Screened lost 0.13 recoveries and V F1 fell slightly. The
[study](../research/reviewer_drift.md) distinguishes the original policies
from exploratory variants and the fresh matched comparison.

## Adaptive reviewer weights, ambiguity and V risk

Commit acc1e1e froze an allocation policy and development cutoffs.
In the first two error streams the mean V harm fell under abrupt drift
but the mean V F1 also fell. Two further streams tested shared historical
rates and corroborating original-class evidence. An exploratory seeded
tie policy in stream 17 reduced mean false F from 19.54 to 16.14 and
incorrect V changes from 3.09 to 2.41 with A-only and B-only abrupt
drift equally weighted. Pooled V F1 held across nine scenarios, but
there were cohort-specific losses and some V precision tradeoffs.
See the [full study](../research/reviewer_weighting.md) for role gaps,
paired variability, development assumptions and reproducible commands.

## V safety by group and patient

The thresholds frozen in cbabfe4 used four development folds. The
first contextual rule lost true F on streams 17 and 18. Commit 0d737a4
retained the cold-start floor for the follow-up. On stream 19 the
revised rule retained 182 correct V across 2,304 paired trials without
losing a recovered F. Against Symmetric there were no observed V
precision, recall or F1 losses on comparable record or cohort pairs.
Against Screened there were still 15 cohort-scenario F1 losses.
See the [paired study](../research/group_safety.md) for all comparators,
record totals and limitations of repeated simulated reviews.

## Safe policy improvement and counterfactual V retention

Commit 766374c fixed the modeled loss, thresholds and simultaneous
record-level tests before stream 20 scoring. Across 149 earlier records
the candidate retained 347 additional correct V in 2,304 paired trials
versus Symmetric without losing a recovered F. Against Screened, V F1
fell in 129 earlier and 23 new record-scenario pairs. A truth-assisted
bound leaves at least 74 and 16 of those losses for a veto-only policy.
Twenty-eight unused LTAFDB prefixes provided negative controls with
no reference F. Only one earlier record passed the strict joint test
against both references. See [the full report](../research/safe_improvement.md)
for support exclusions, per-record estimates and the failed release test.

## Two-lead adaptive peak validation

Commit e7a59f5 fixed the periodic artifact rule on 16 AF prefixes.
The primary replay removed 5,352 unmatched V on 28 evaluation prefixes
and 5,963 on 28 other one-hour recordings. Only two removals were
within two seconds of any reference. None were matched and N, S and F
calls stayed identical. A supplemental classifier frozen in d20527b lost
two correct V in SVDB. An exploratory persistence check avoided those
losses but all its incremental exclusions came from one recording.
See [peak validation](../research/peak_validation.md) for annotation
coverage, intervals, controls and reproducible commands.

## Patient-local QRS templates and lead timing

Commit 55356f2 fixed the first morphology rule. It removed a matched
N reference at minutes 60–90. Commit 7dbc18e added a recurrent primary
morphology safeguard before scoring minutes 90–120 on the same
56 LTAFDB identifiers. Twelve of 100 unmatched V disappeared from
annotated intervals. False V fell from 2,587 to 2,575. There were no
additional missed references. The 150 ms sensitivity check reproduced
this decrease. See [the full study](../research/qrs_validation.md)
for class tradeoffs, calibration reuse and the temporal split.

## Reclassifying N and S beats called V

Commit 267c809 froze a morphology and RR rule with zero calibration
errors at thresholds widened by 10%. The first policy made 21 N/S
errors in a separate set of 28 AF identifiers. Commit 5cdcacb added
rhythm constraints before the final test. In minutes 150–180 of 56 AF
recordings the revised policy reduced false V from 1,820 to 1,810.
All ten corrections were N. In 90 European ST-T recordings false V
fell from 758 to 689 and V recall remained 94.51%. Correct F stayed
at zero out of 50. See the [study](../research/beat_reclassification.md)
for the original failure, class metrics and grouped uncertainty.

## Pre-QRS and rhythm recurrence

The initial uncertainty threshold blocked all N gains after a V beat
in SVDB 802 closely resembled N. We added minimum separation from V
and restricted the early S route. Both development groups were used
in revision. Commit 6630497 fixed the rule before evaluation.
Among 112 held-out subjects it recovered 114 N and one S, with
coverage rising from nine to 12. During two later hours of 56 AF
recordings it recovered 95 N and four S. Coverage rose from seven to
15 patients. Removing the patient-relative rank lost a true V in the
historical held-out comparison. See the [paired results and limitations](../research/p_rhythm.md).

## Patient-balanced contrastive S/V learning

Commit 2751ac3 froze the encoders and adaptive cutoffs. The initial
historical evaluation lost eight correct V calls. Commit 672885f
added coupling and pause checks before two additional controls.
In retrospective SVDB rotations the guarded model reduced S called V
from 1,086 to 1,081, with V recall unchanged. The binary control
recovered two S beats and the fixed cutoff recovered five. Gains
were confined to three recordings and the bootstrap interval included
zero. The [study](../research/sv_clusters.md) documents the previous
use of these recordings and the separate AF and INCART results.

## Residual P timing and altered QRS morphology

The [timing study](../research/pt_timing.md) used SVDB 852 in development.
The first rule in c41e530 introduced four V errors and one N error
in historical replay. The revised rule in 35e339c lost 13 correct V
calls in the separate Long-Term AF record 01. Limiting the normal-like
route to a coupling interval of at most 450 ms in fb0baad removed
those losses. The final replay recovered 24 S across three SVDB IDs,
including 14 in 852. Removing T subtraction recovered only 16 in SVDB.
On 16 additional NSRDB waveforms no beats met the eligibility criteria.
The new cohort had only one S called V and no correct V to protect.
Independent benefit remains unconfirmed.

## Tracking QRS morphology with a temporal graph

Commit 273cf34 fixed three model families with three seeds each.
Record 852 was excluded from weight fitting and used for policy
selection. In 178 separate historical groups the first ensemble
recovered six S beats and introduced one N error in AF 203. Commit
8a51c91 added a local rhythm check that prevented this error on
replay. A subsequent evaluation on new LTSTDB blocks covered 80
patient groups and preserved all 699 correct V calls. No S met the
eligibility checks in that cohort. See the [paired results and
selection counts](../research/beat_graph.md).

## Percentiles, graph attention and disagreement

Commit `6a1c01b` locked ten GAT models and the initial decision rule.
Three lost V and two incorrect N changes on historical evaluation led
to revised rhythm, morphology and agreement checks in `5e7335e`.
The revised gate preserved V and recovered eight S in 852, six in 892
and two in LTSTDB s30771. A subsequent 86-window temporal replication
recovered no additional S. Removing SVDB from GAT fitting cost 14 V
in 841, so this transfer model was rejected. See the [paired replay,
controls and replication](../research/percentile_gat.md).

## Conditional graph alignment and paired consistency

Commit `e84f545` locked four three-seed variants. The initial gate
changed six true V beats. Commit `359e980` revised the gate before
testing the third LTSTDB intervals. None of those intervals changed.
A separate three-fold refit lost 29 V in 880 and one N in 852.
A subsequent veto on ambiguous recurrent V shapes blocked all 30 errors
in the same folds and retained eight S recoveries. A fit without SVDB
recovered nine S across three IDs. All refits affect the last layer
only. See the [paired counts and controls](../research/domain_graph.md).

## Hard negative mining and patient-exclusive calibration

Commit `8327930` fixed masked ECG encoding, morphology-aware mining and
three-way calibration inside each outer patient split. The locked policy
made no changes. The 0.75 confidence comparison lost four V and changed
four N. At ten reviews per group the mined ranker retrieved 295 S from
1,335 candidates, compared with 301 without mining. Commit `efe5f8b`
fixed the exploratory review flags after historical inspection and
before external scoring. On 18 additional hours these flags identified
two S in Long-Term AF record 22. Neither NSRDB recording contributed a
candidate. See the [LOPO study](../research/encoder_lopo.md).

## Multiscale attention, cross-patient positives and calibrated S scores

Commit `85daeb6` fixed three seeds per variant and disjoint patient
partitions. Initial decisions cost two true V in Long-Term AF 121.
Commit `f3f338b` fixed a subsequent morphology guard before scoring
LTSTDB, NSRDB and 100 additional intervals in returning patients.
The guard made zero changes in these 374 windows. It corrected four S
in 852 and three in other historical test groups used during revision.
The paired log loss improved on average in historical test groups
and worsened in LTSTDB. See the [comparisons and bootstrap intervals](../research/multiscale_transformer.md).

## Cross-patient prototype retrieval

Commit `91ed8e9` fixed a bank of 925 examples and 118 prototypes from
58 fitting groups and calibrated scores on 31 separate groups. The
initial rule changed three N in SVDB 852. Commit `c094609` fixed a
revised guard before replay of 374 windows. It abstained throughout
that subset. Commit `fa02742` defined a separate transfer analysis
with 12 nonempty SVDB folds and 19 nonempty LTSTDB folds. SVDB log
loss worsened under the joint calibration. At one review per group
the joint score retrieved six LTSTDB S compared with three for the
incoming Transformer. See the [paired report](../research/cross_patient_retrieval.md).

## Adaptive prototypes and conformal calibration

Commit `c2a6b28` froze score fitting and a separate 20-group risk
threshold. The initial rule made zero changes across 238 held-out
historical groups. After inspecting error patterns, commit `354937c`
fixed a stricter morphology check and a separate exploratory route.
The latter recovered one S each in SVDB 844 and LTSTDB s20611. Those
changes are outside the conformal risk claim. The combined policy
changed seven S correctly over 1,348 windows at both tolerances.
A paired bootstrap found broad uncertainty and LTSTDB ECE increased.
See the [calibration and risk analysis](../research/morphology_risk.md).

## Domain-conditional thresholds and temporal votes

Commit `3369d6d` specified the patient penalty, RR voting and partitions.
Commit `d247cb9` fixed the fitted heads before evaluation. The original
rule recovered 31 S in LTSTDB and incorrectly changed three N in SVDB
852. Commit `3ee0551` added a retrospective consensus rule. Its single
V loss in fitting record 841 led to a veto when an ordinary match was
close to V and failed the original cutoff. The final replay had 34
correct changes and zero incorrect changes in 1,448 windows. See the
[controls, uncertainty and refit without s3077](../research/patient_metric_voting.md).

## Patient-balanced metric learning and leave-one-patient-out calibration

Commit `62b49ba` froze the donor-balanced metric, worst-patient loss,
two controls and 52 calibration fits. The original rule changed one
N in the 222-group evaluation and three N in SVDB 852. Commit
`8386e7d` fixed a retrospective revision before checking 70 additional
hours. The revision recovered 20 S across four held groups and one
in 852, with no class regression at either tolerance. It made no
changes on the reserved hours. Equal patient weighting without DRO
recovered one more S in the held cohort but had higher mean and worst
log loss. Both had worse maximum log loss than the prior probabilities.
See the [paired controls and uncertainty](../research/patient_balanced_dro.md).

## Multi-view ensemble and adaptive candidate generation

Commit `c431cb7` fixed five waveform branches, separate calibration
for inherited and added candidates, and disagreement penalties. The
locked rule recovered four S in two held groups and none in SVDB 852.
Its SVDB Brier worsened from 0.09377 to 0.11530. The post-hoc mean
reduced this to 0.06138 on the same 1,259 candidates, but calibration
in 852 worsened. Retrospective QRS and joint votes yielded nine held
corrections plus three in 852. Tightening all extra gates by 0.05 lost
all three in 852. Loosening them introduced six errors in the archive.
See the [study and sensitivity checks](../research/multi_view_morphology.md).

## Temporal contrastive learning and selective risk

Commit `cdc430d` froze a temporal encoder trained on 60,362 examples
and separated probability fitting from risk estimation. The pooled
rule changed one N incorrectly and the secondary SVDB hypothesis
changed two N in 852. Commit `073715d` fixed a retrospective revision
before testing the partial final hours. In historical replay it
recovered ten held S across four patients and six S in 852. The
revised score lowered mean Brier in the held cohort, while average
individual ECE rose. See the [calibration controls, coverage and
sensitivity analysis](../research/temporal_contrastive_risk.md).

## Hierarchical calibration and external abstention

Commit `2e11539` selected MGH/MF records by reference counts. Commits
`a266c4e` and `56203a7` fixed a hierarchical logistic fit and decision
rules before external scoring. The fit used 6,999 candidates from 40
calibration patients and a separate 41-group risk threshold. Of the 40
selected external records, two lacked a second ECG channel and two
shared a waveform. The 37 unique signals included 25 with S called V.
No automatic change passed the gates. Applying only the posterior
mean threshold would correct 96 errors while making 33 incorrect
changes including five true V. The hierarchical model reduced average
individual ECE historically but increased it externally. See the
[paired results and gate analysis](../research/hierarchical_abstention.md).

## Domain-adaptive calibration and selective experts

Commit `4bade2f` reserved 40 MGH/MF signals. Two single-lead records
were excluded. Commit `c20321e` fit three specialists and calibrated
by source. Commit `7f24a86` fixed a historical recurrence hypothesis
and review budgets before scoring new records. The population mixture
assigned low probabilities to the four recovered S in 852. On new
records Brier fell from 0.08696 to 0.07324 but mean individual ECE
rose from 0.10809 to 0.11311. Both review methods found 39 S in 98
proposals. No new automatic correction passed all gates. See the
[paired controls and limitations](../research/selective_experts.md).

## Class-conditional calibration and patient memory

Commit `fe7ac93` fixed a six-way model and a matched memory ablation.
Policy `c3b0177` expected a saving of 3.83 on sample three but lost
four units on four reference N beats in mgh019. Commit `6180b11`
preserved the failure and reserved a fourth sample. Revised policy
`2ede80c` required additional support for dense neighbourhoods.
In retrospective replay it recovered seven previously held S, seven
in sample two and one in sample three. The new fourth sample had
no active corrections and worse S Brier than the previous mixture.
The memory override for 852 remains experimental. See the [paired
cost and calibration report](../research/class_conditional_memory.md).

## Label shift, patient RR updating and robust prototype checks

Commit `857a12c` reserved 33 MGH/MF records. Commit `c2ca782` fixed
the scoring policy before external evaluation. The [paired analysis](../research/label_shift_bayes.md)
shows improved probability estimates on SVDB 852 and worse mean
patient S Brier on the historical held group, the new MGH/MF sample
and ST Change. The 32 primary fresh records contained six eligible S
errors. All six failed both risk and prototype checks. Removing the
checks except positive savings would change six reference N beats
incorrectly. A separate replay of mgh070 using II and I added one
unchanged S error. No production promotion.

## Reliability-weighted S/V fusion and optional agreement route

Commit `ca84c5e` reserved twelve SDDB windows and four single-lead
MGH/MF records. Commit `7939925` froze donor banks, Brier weights
and risk penalties before external scoring. All three known 852
conflicts passed via the anchor route. No development patient supplied
an example of that route. Removing independent donor checks cost a V
beat on the historical grid. Commit `1e1408e` archived the primary
outcomes and froze the exploratory agreement rule. Its two mgh237
recoveries are retrospective. The ten remaining ST Change controls
provided one S-to-V error and no changes. The [full report](../research/reliability_fusion.md)
separates previously examined records from new intervals and controls.

## Aligned donor evidence and outlier detection

Commit `96b5484` reserved 52 Icentia single-lead patients. Commit
`1fdf0ec8` froze donor banks and distance bounds. The primary rule
abstained on that sample. Unaligned comparisons would have lost two V
beats. Commit `8b2f513` archived this result and fixed the supplemental
rule before 40 further patients. On this confirmation cohort both
policies recovered three S beats on two patients, leaving 864 errors
and no observed incorrect changes. The second route only added gains
in replay. The [paired analysis and detector audit](../research/cross_patient_alignment.md)
separate end-to-end classification from peak matching.

## Robust normalization and multi-scale QRS verification

Commit `815ef9b` locked 80 consecutive Icentia patients. Commit
`cc0aa59` froze rescue rules and 32 further S-enriched records.
Normalization alone introduced many unmatched peaks. Verification
reduced them, while accepting all verified classifications reduced
enriched S precision and development V precision. The targeted
policy improved S recall by 0.03 and 0.59 percentage points on
the two new samples and removed 110 covered false peaks in total.
Both patient bootstrap intervals for recall gain included zero.
Four historical INCART controls had 134 F references and no correct
F calls under either policy. The [paired analysis](../research/robust_single_lead.md)
keeps the detection, classification and artificial challenge results
separate.

## Patient templates and calibrated recovery decisions

Commit `712f151` fixed the RR, QRS and confidence model before scoring
12 new patients. Commit `72b8cef` retained the 85 additional correct
S and six errors, including two patient-level precision losses.
Commit `35ad072` fixed the interval consistency rule and second screen.
The [full results](../research/recovered_beat_classification.md)
separate retrospective gains from seven further patients. The latter
gained 23 correct S calls with the stable rule and 27 with the first
rule. No scorable incorrect additions occurred there. Of the 23 S
gains, 21 came from p01345. The bootstrap interval included zero.
INCART impulse controls did not demonstrate useful F sensitivity.

## Patient-balanced S and V recovery

Commit `0832e53` fixed the first rule before two screens. The first
eight patients gained 36 correct V and three correct S. The next
seven gained 14 correct V, but a V in p02008 was called S. Commit
`fe98507` records the S precision loss. Commit `d13c610` fixed
a timing and morphology veto plus a route for less common V shapes.
The [third screen](../research/ventricular_recovery.md) yielded
five new patients. The refinement added three correct V in a second
patient compared with the first capped rule. Both policies gained
one correct S in a previously uncovered patient. The V calibration
error rose after calibration in this sample. Both 95% recall gain
intervals included zero. Next evaluations should measure gains
after excluding the largest contributor on larger independent cohorts.

## Patient-invariant morphology and Group DRO

Commit `c3244cb` fixed the first adaptive rule. Commit `5433d85`
archived the first 40 independent detector failures. V gains reached
three previously uncovered patients, but the S rule called two N
beats S and lowered precision for two patients. Commit `a247081`
fixed a stricter S timing check and a fresh 96-record screen.
The [paired results](../research/patient_invariant_recovery.md)
show two additional correct S and one V on 11 qualifying patients.
Both recall gain intervals include zero. Patient p03718 accounted
for 83/86 V recoveries. In historical replay p02173's share fell
from 55/58 to 55/65 without losing any V. Matched training runs
showed lower patient centroid dispersion and a lower mean AUC on
the calibration patients. Future work should target missed reference
beats in patients without any correct S or V, including the 1,450
unrecovered V in p02833.

## Paired intervals and multiscale QRS recovery

Commit `44f3477` froze the first multiscale policy. Commit `5b1709c`
recorded five additional correct V, 77 additional correct S and
five extra S false positives on 32 new patients. Individual S precision
fell in p04332. Commit `407b198` required three RR votes and added a
second V pass after suppressing weak interval boundaries. Replaying
the 32 patients gave 87 correct V and 59 correct S gains with two new
S errors. The next 13 patients yielded 19 correct V gains. Commits
`b4044bc` and `1063b9d` defined a final screen including all 77 eligible
dual-class records from 360 candidates. Three more correct V came
from one of eight qualifying patients. The [paired analysis](../research/multiscale_ventricular_recovery.md)
keeps the samples separate. The gain interval included zero. The
next priority is to identify false S calls inherited from previous
stages, especially the 162 in p03956, and confirm the rhythm override
on separate high-burden recordings.

## Pre-QRS coherence and patient-adaptive S decisions

Commit `5103ff0` fixed a template coherence veto on irregular
segments and a separate X-to-S recovery rule. The 165 development
patients gained 51 true S without a new scored false S. Removing
p03956 still left 29 fewer false S. The first independent screen
retained 22 of 144. The only four prevented errors came from
p05267, whose coherence moved above the threshold in both
alternating anchor subsets. Two additional S calls lacked labels.
Commit `8a3a298` selected a second stress sample without changing
the algorithm. The 23 qualifying records from 100 produced no
change. The rhythm-only comparison outperformed the combined rule
on both fresh samples but lost 1,502 net true S in development.
The [full report](../research/pre_qrs_rhythm.md) includes paired
intervals and the negative coverage result. Next investigate
window-level stability in mixed rhythms, including the remaining
118 false S in p02571, and separate missing peaks from unresolved
classifications in new low-burden recordings.

## Local template stability and isolated S recovery

Commit `8fb2084` fixed the initial local rule. It gave 27 more
true S and 84 fewer false S across 210 development patients, but
no changes among 23 independent failures. Three misses with negative
pre-QRS correlations informed the isolated-beat extension, making
that first sample a revision set. Commit `e5b9180` fixed the
extension and listed 175 unused S-positive segments. Eighteen
qualified. Two S in p05182 and one in p05487 were recovered with
no additional errors. Removing the closest anchors preserved all
three gains. Two of the 37 scored withdrawals in p02571 reverted
under this perturbation. See the [full results](../research/local_rhythm.md).
Next validate suppression on fresh mixed-rhythm and S-negative
recordings, and study the 81 remaining false calls in p02571.

## Coupling interval and pre-QRS cluster replication

Commit `d4bae0b` froze the combined rule. It withdrew 68 false
S during development, including 17 in p02571. All 44 scored gains
in the first independent sample came from p06373. Commit `0f264e0`
locked a second screen of 64 records from 400 new candidates.
Fourteen qualified. The rule removed six false S in p06697 and
11 in p06753. Both alternating anchor subsets preserved 49 of 61
pooled scored withdrawals. The combined precision gain interval
included zero. In the [comparison](../research/adaptive_coupling.md)
timing alone withheld 151 false S with the same recall. Future
work should test the simpler rule on mixed rhythms, especially
the remaining 64 false S on p02571, while protecting true S.

## Selective morphology and patient threshold sensitivity

Commit `ff1ea96` locked the rule and 200 mixed N/S records.
Fourteen qualified. Commit `41651df` locked a further 60 ranked
by short-long N cycles. Seven qualified. The [study](../research/adaptive_rhythm.md)
retained 763 true S across 21 independent patients with no reduction
in errors. The patient ratio gate excluded all 120 false S in
p08330 from the weaker route. In development, omitting p02571
lowered the threshold from 0.88 to 0.84 and cost seven correct S
on that patient. Keep both records in development for future work
on local alternatives to the patient-wide gate.

## Temporal contrast and local decision boundaries

Commit `0a81284` froze the projection, scoring and independent screen.
Of 144 new participants, nine mixed and nine S-negative patients
qualified. Seven false S in p09392 passed the eligibility criteria.
None exceeded the boundary. The [study](../research/local_rhythm_contrast.md)
found two additional development withdrawals from contrast versus
recalibrated local rhythm. Eleven of 43 refits lost true S with fixed
thresholds. Raising both by 0.005 prevented these losses across refits.
Future testing should separate candidate coverage from threshold risk.

## Patient-balanced rhythm learning and guarded calibration

Commit `53b5d32` froze an ensemble and three empirical thresholds.
The first independent screen lost eight S for one corrected N.
Commit `887e00d` added recurrence and model omission checks.
In [development](../research/adaptive_expansion.md) the guarded policy
corrected 85 beats compared with 31 under previous eligibility.
In a second screen of 80 new participants, 14 qualified and none
received corrections. Two patients with high scatter accounted for
311 of 331 remaining false S. Reserve new patients for future tests
of high-scatter rhythms.

## Multiscale irregular RR and distributionally robust calibration

Commit `51e0d69` froze the [study](../research/high_variability_rhythm.md)
at a 0.070 lower-score threshold. The two targets informed design and
were excluded from threshold fitting. The 160-patient screen yielded
34 independent sparse-detector records. False S fell from 447 to 87.
Excluding p03991 leaves 82 confirmed corrections. The patient bootstrap
interval for the precision gain included zero. Treating unscored calls
as adverse in calibration raised the cutoff to 0.132 and removed every
independent correction. Retain the coverage and missing-label sensitivity
results together. Test mixed N/S episodes in new patients before
considering any deployment change.

## Mixed N/S episodes and patient sensitivity

Commit `97fa63c` fixed an 80-tree model and six episode thresholds.
The [first study](../research/rhythm_regimes.md) corrected 67 N in
mixed development records but no independent cases. Five final-stage
patient refits lost 13 S. Commit `bee61b6` added a veto calibrated on
those folds before scoring the separate low-burden replication. The
veto retained 15 N corrections and removed all observed S losses on
fold replay. In replication it retained the p02741 correction and
routed p08896 to review. Ten of 16 remaining false S were V in p00705.
Keep this replication separate from future assessment after further
design work on those records.

## Patient-specific ventricular morphology

Commit `0ce8389` fixed the two QRS routes and worst-patient thresholds.
The [development comparison and independent screens](../research/ventricular_verification.md)
showed 32 confirmed S-to-V changes on 433 development records, including
all ten targeted errors in p00705. Omitting patients from calibration
exposed two S losses and two unscored changes. The fixed thresholds
made no changes on 19 eligible new patients or nine additional mixed
patients. The separate impulse challenge contained no V-to-S errors.
The [opportunity ledger](../research/results/vq-opportunities.csv)
accounts for all four independent misses at both matching tolerances.

## Low-amplitude ventricular recovery

Commit `1d6d506` fixed the morphology archive, adaptive templates
and risk thresholds. The [comparison](../research/low_amplitude_verification.md)
recovered eight V across six development patients, including the
four in p06293, p08616 and p09998. Four changes survived every
single-donor removal. Threshold refits lost two S and switched two N.
The full policy made no changes in 26 eligible new records out of 160.
Without retrieval the policy corrected two new errors but lost seven
development S. Keep the [disagreements](../research/results/lav-disagreement.csv)
separate from automatic corrections.

## Adaptive retrieval weighting

Commit `e98fd6a` fixed the [patient-calibrated fusion rule](../research/adaptive_retrieval_fusion.md)
before new scoring. It recovered seven V across 487 development
records. A fixed retrieval weight recovered four and local evidence
alone recovered seven. Removing the candidate count penalty lost
20 S. All seven corrections survived individual donor removal at
the new stage. No changes occurred in 14 eligible new patients
out of 160 screened. The [event audit](../research/results/arf-events.csv)
records seven new V-to-S errors in p09482 at both tolerances.

## Patient-specific relaxation of candidate thresholds

Commit `9911024` froze the [consensus model](../research/morphology_consensus.md)
before independent scoring. The fixed gate recovered five V and the
adaptive gate recovered 12 across 501 development patients. All seven
p09482 changes survived removal of any single peer. On p05428,
13 of 24 such trials retained the correction. Of 160 newly screened
patients, 22 qualified. No labels changed and one V-to-S error
remained in p06042. The [event audit](../research/results/mcg-events.csv)
includes detections and residual errors at both matching tolerances.

## Isolated beats and cross-patient morphology prototypes

Commit `9385df6` froze the [three verification routes](../research/isolated_beat_verification.md)
and 1,493 prototypes from 310 patients. Exact timing recovered
nine V. Tolerant alignment recovered 27 across five development
patients. All 19 target corrections survived each single-donor
deletion. Shortening the pause gate by 50 ms added eight V and
five unscored changes, so the primary rule retained 950 ms.
Of 160 independent s00 records, 23 qualified. No labels changed.
None of the 160 supplementary segments met the sparse criterion.
The [native transfer experiment](../research/results/ibv-transfer.json)
uses a separate baseline on 12 non-sparse recordings.
It reduced V-to-S errors from 14 to 12, both gains on p10432.
One additional change on p01773 had no scorable reference.
Coverage remained at eight patients with a correct V.

## Patient-adaptive pauses and local versus cross-patient evidence

Commit `5904c5b` froze the [three routes](../research/patient_adaptive_pauses.md)
before independent scoring. Adaptive pauses recovered eight V in
p04608 versus one with a fixed 950 ms threshold. The native routes
recovered four in p07908 and three in p10432. The independent
native comparison reduced V-to-S errors from 93 to 89 and increased
S precision from 56.30% to 56.78%. Both gains in S precision and
V recall had bootstrap intervals including zero. The only independent
sparse error remained in p07819. Increasing local agreement by
0.05 in a [development perturbation](../research/results/apv-stress.json)
changed an S prediction to V on one reference N beat.

## Beat context and competing morphology evidence

Commit `fdd73e6` froze the [local ridge models and decision rules](../research/beat_context_morphology.md)
before independent scoring. Development corrections totaled 61 V
across the three design patients. On 36 independent native recordings,
V-to-S errors fell from 95 to 94 and S precision rose from 36.33%
to 36.36%. The sole sparse error remained in p09209. All 57 residual
errors in p09355 lacked close V support. A simulated 0.05 increase
in relative amplitude lost four development S beats in the
[sensitivity analysis](../research/results/bcm-stress.json).

## Direct morphology transfer and robust calibration

Commit `6d5473a` froze the [transfer models and calibration](../research/cross_patient_waveform_transfer.md).
The initial rule recovered 74 of 93 development errors and mislabeled
one true S in p02131. Raising all three limits by 0.025 preserved
67 development corrections and avoided that loss. Commit `c8d7dec`
reserved 36 additional patients to test this choice. Their only
change was unscored in p00267. No independent V was recovered.
The [exploratory cross-validation](../research/results/cpt-crossfit.json)
found no unanimous decision across four patient-disjoint fits per
test fold.

## Rhythm-conditioned morphology and narrow QRS complexes

Commit `0bd56d9` froze [two patient-balanced contrasts](../research/rhythm_conditioned_ventricular_detection.md)
learned from 309 donors. The initial limits recovered 14 V and
changed two N and one correct S to V on 48 patients. The strict
arm retained 11 recoveries with no additional changes. After
`179a7bc` it lost 12 S in p04795 and recovered zero of 299 V
in a separate 36 patients. Commit `f411af3` added relative width
and local V support checks, removing all 12 errors and nine correct
recoveries in retrospective replay. In the [final sample](../research/results/nqr-guard.json)
only one of 250 residual S calls was eligible. None exceeded the
decision limit. All 28 V-to-S errors remained across three patients.

## Adaptive candidates and four-view ventricular verification

Commit `0d3aa3a` froze the [initial rule](../research/adaptive_ventricular_candidates.md)
against the prior guarded predictions. The first 60 patients yielded
19 recoveries plus one N incorrectly moved from S to V in p03768.
Commit `0725683` raised the supported margin to 0.15 and reserved 32
more patients. This withdrew the N change and three correct recoveries
on the first comparison. In [confirmation](../research/results/amv-final.json)
five of 91 errors entered verification, up from one. No correction
was accepted. Removing the uncertainty penalty would have recovered
one V in p06187 but caused two false V calls on the first comparison.

## Continuous morphology and uncertainty calibration

Commit `b82ed54` froze the [four-route comparison](../research/continuous_morphology_retrieval.md).
Refitting calibration across five patient folds lost one true S,
changed a misclassified N to V and changed one Q. Commit `2bf8c24`
added a strict sensitivity arm. Neither arm corrected a beat on
the first 64 patients. Commit `3953da8` added inverted and reduced
amplitude routes. They recovered 12 V in p02307 and two in p07645
retrospectively. In [replication](../research/results/cmr-replication.json)
the number of patients with eligible V errors rose from one to five.
No automatic change occurred in any arm.

## Polarity-invariant learning and group-conditional calibration

Commit `5b8e764` froze [the metric, prototypes and four group limits](../research/polarity_invariant_prototypes.md)
before the first 40-patient comparison. Only the model with retrieval
corrected a V in p10473 at both matching tolerances. Commit `d51ddde`
reserved 20 more patients. They had no remaining V-to-S errors.
Both patient bootstrap intervals for improvement included zero.
Leaving each development patient's controls out in turn recovered
39 V but changed one correct S, four N previously called S and three
unscored Q to V. The stricter margin still lost the S.

## Patient-level hierarchical calibration and threshold sensitivity

Commit `337e40b` froze the [multiple-prototype comparison](../research/hierarchical_morphology.md)
and patient reservation. One prototype per class recovered 16 V on
development data and multiple prototypes recovered 30. Neither changed
an independent prediction. Of 56 independent errors, 32 had short
following intervals, two failed coupling criteria, one lacked valid
inputs and 21 scored below the base thresholds. Removing the Bayesian
penalty introduced one incorrect V and two unscored changes without
recovering any V in this sample.

## Short-pause detection and alignment

Commit `e2de35d` froze the [dual-window verifier](../research/short_pause_ventricular.md).
The global RR comparison recovered 13 development V, local RR with
original windows recovered 32, aligned windows recovered 34 and
the combined policy recovered 38. The first independent comparison
recovered one V in p10672. Commit `395c2c8` reserved 24 additional
patients with short intervals. All 14 errors remained. Reference
timing in p10672 confirmed a following interval at 69% of typical RR.

## Multi-beat tracking and patient-specific RR variation

Commit `3e71183` froze the [NCV verifier](../research/non_compensatory_ventricular.md).
The fixed spread recovered 16 development V and the single-beat
variant recovered 18. The full model recovered 23, including all 17
target errors. Fourteen target beats had short reference intervals
and three had longer intervals. All seven errors in the first
independent sample scored below threshold. Commit `0926d4c` reserved
later segments from 24 other patients before replication. Of 39
additional errors, four failed eligibility and 35 fell below the
limits. Pooled independent V recall remained 906/1,074 at ±100 ms.

## Cycle-length disentanglement and adaptive margins

Commit `106723b` froze the [CLD model](../research/cycle_length_disentanglement.md).
The shared threshold recovered 12 development V and removing explicit
cycle terms recovered 26. The complete model recovered 35. Removing
transfer exchanged one correct decision for another. Of 15 independent
errors, 14 scored below threshold and one was ineligible. Commit
`029bb69` reserved 24 more patients. They had no V-to-S errors
and no label changes. Across 60 independent patients V recall stayed
at 1,997/2,139 and V precision at 1,997/8,621 at ±100 ms.

## Artifact rejection and patient-adaptive peak expansion

Commit `926f95e` fixed the [first verifier](../research/artifact_ventricular_detection.md)
and reserved 48 patients. It recovered three V and lost one in p00962.
Commit `dad5b76` added a morphology and timing safeguard before testing
32 other patients. At ±100 ms the revised model recovered three V in
p04558, lost none and suppressed three scored false V across three
other patients. The 60 design patients retained 117 of the 127 target
misses. Three patients accounted for 3,830 of 3,878 fewer false V there.

## Low-amplitude QRS and cross-patient morphology retrieval

Commit `b53e9e6` froze the [local and retrieval rules](../research/low_amplitude_qrs_recovery.md)
before testing on 48 patients. Both recovered six V in p01313 and one
in p06728. Commit `79ed484` reserved 24 more patients for the same model.
Both rules recovered one V each in p04570 and p05068. Their union added
no further independent gains. All nine recoveries were missing peaks.
At ±100 ms pooled V precision rose from 15.392% to 15.640%. The second
sample had 1,519 false V in p03890 alone. The target cohort retained
113 of the 117 misses, excluding 15 separate V called S.

## Normal morphology and recall-constrained V suppression

Commit `11d1bc4` fixed the [V verifier](../research/patient_normal_morphology.md).
The first 40 patients had 13 fewer false V but the initial restoration
rule added a false N on p04435. Commit `5157d91` restricted automatic N
restoration to repeated wide morphology and reserved 24 more patients.
Confirmation had ten fewer false V with no lost V or new false N.
Pooled precision rose from 62.988% to 63.819% with 1,113/1,212 recall.
No independent patient received an automatic N under the revised rule.

## Cross-patient retrieval and uncertainty-calibrated reclassification

Commit `808b2da` fixed [retrieval and verification](../research/normal_template_retrieval.md)
before independent evaluation. At ±100 ms, 54 false V became correct N
and 14 extra peaks became X. Fourteen X became correct N. No correct V
was lost at either tolerance. Of the 68 fewer false V, 39 came from
p06781. Only one S was labeled X at ±100 ms and it remained X.

## Retrospective S review

Commit `510276e` froze the review score and strict threshold using 572 fit
and 143 calibration patients. No calls met the strict threshold on the 36
and 24 historical CLD patients. A subsequent exploratory queue prioritized
30% of stable calibration false S calls. It captured 142/612 historical
false S at ±100 ms and 142/608 at ±150 ms. It also flagged a true S on
p04989. [Results and replay instructions](../research/s_review.md) separate
these samples from the two NPR targets. No automatic changes were applied.

## Bounds on N-to-S errors and an equal-workload comparison

On p08500_s07 and p09882_s12 the pooled and patient-level counts constrain
N-to-S errors to 249–265 at both tolerances. A historical CLD experiment
with 171 slots flagged 90 false and 68 true S calls at ±100 ms when ranking
for confirmed N. The original queue flagged 142 false and one true S.
[Comparison and limitations](../research/s_review.md#alternative-ranking-at-the-same-workload).
No target waveform replay or new patient evaluation is claimed.

## Recurrent S calls in a separate review tier

Commit `2934098` froze a local timing rule after calibration on 143 patients.
The two historical CLD samples had zero priority changes. Across five
rotating groups of the 715 development patients, 1,513 false calls and
no true S moved to the second tier at both tolerances. The
[workload comparison](../research/s_context_review.md) did not support
adopting the rule. No beat was relabeled.

## N matches behind two large S error clusters

Replayed the five S review rotations and traced the conditional counts on
p03288 and p02862. Of 1,109 queued N matches passing the neighbor and
early timing conditions, 1,102 passed both remaining checks. On the first
historical sample, density selected 57 errors from one patient and one
correct S. It selected nothing on the second sample. See the
[patient comparison](../research/s_context_cases.md) for limitations.

## Pre-QRS residual versus QRS mismatch

Compared patient medians from 171 N-only and 104 S-only CLD control
donors. Pre-QRS residual was larger for the S donor in 51.6% of pairs
with half credit for ties (95% patient bootstrap interval 44.5–58.4%).
Excluding both target patients gave 51.6%. See the [audit and raw replay
instructions](../research/s_pre_qrs.md). No suppression rule was added.

## RR, QRS and peer evidence after NCV

Five patient rotations separated fitting, threshold calibration and testing.
At ±100 ms the combined review flagged 765 of 5,118 false S and 33 of
2,613 correct S in development. The latter exceeded the 1% calibration
target. The separate historical comparison flagged 250 of 1,051 errors
and zero of 139 correct S. [Paired comparisons](../research/s_rr_qrs.md)
showed no clear advantage over RR alone at equal workload.

## Recording-level RR variability for S review

Five patient rotations tested calibration in three RR variability bands.
Adaptive RR flagged 355 false and 10 correct S calls at ±100 ms on
development patients. Conservative fixed RR flagged 948 false and 15
correct calls with a larger review workload. In the 41 historical patients
the respective error counts were 51 and 224 with no correct S flagged.
See the [comparison and individual retention checks](../research/s_rhythm_cutoff.md).
