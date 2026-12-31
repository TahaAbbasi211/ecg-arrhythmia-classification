# Episode-level S-to-N correction in mixed rhythms

This experiment extends the [high-variability policy](high_variability_rhythm.md)
on the same single-lead recovery timeline. All changes occur in offline
research code. Production, mobile assets and the peak detector are unchanged.

## Development results and patient concentration

The previous 360 development and 34 evaluation patients now form one
development set. All 394 records enter the comparison. Of these, 252
have both N and S annotations. The guarded results use one-to-one
matching at ±100 and ±150 ms. Missed and unresolved beats remain in
recall denominators. Both tolerances agree on the changed beats.

| Development set | Patients with confirmed gains | Confirmed N corrections | Unscored switches | Retained for review |
| --- | ---: | ---: | ---: | ---: |
| All 394 patients | 18 | 47 | 2 | 63 |
| 252 mixed records | 12 | 29 | 1 | 39 |

In mixed records N-to-S errors fell from 674 to 645, while total false S
fell from 783 to 754. S precision increased from 9,721/10,504 (92.55%)
to 9,721/10,475 (92.80%). S recall stayed at 9,721/42,444 and V at
2,228/21,682. Correct N rose from 133,112 to 133,141 of 902,296.
All 29 confirmed changes in mixed records occurred on development data.
p05814 supplied 16 of the 29. Removing it leaves 13.

p03991 was excluded from fitting and threshold selection. Excluding it
from evaluation retained all 47 additional confirmed corrections.
Across the same 394 patients the earlier stage contributed 749 confirmed
corrections, 278 from p03991. Its share of the cumulative gain fell
from 37.12% to 34.92% (278/796). This comparison uses the full development
set throughout. The earlier 77.22% figure used just 34 patients.

Among the previous 11 mixed evaluation patients, the initial version
corrected one N in p01794 and one in p03934 and changed one unscored
call in p04651. The guard routed all three to review. No human
adjudication is assumed. In p02293 the earlier gate admitted two N,
nine S and one unscored call. The new gate admitted eight N, 51 S
and eight unscored calls. None passed the automatic threshold.
All 14 N-to-S errors remain in this record.

## Detection, training and decision rule

1. The [episode detector](../../src/regime.py) partitions the timeline
   into blocks of 24 peaks. Relative RR median absolute deviation
   separates stable, variable and highly variable blocks at 0.05 and
   0.11. Three short intervals below 80% of the median also qualify
   a stable block as variable. Start a new episode when the state
   changes, median RR shifts by more than 12% from the first block,
   or the episode reaches 120 peaks.
2. The [binary classifier](../../scripts/regime_train.py) uses 63
   features, including local coupling, QRS correlation, pre-QRS template
   similarity, patient-relative deviations and episode-level timing.
   It uses 80 boosted trees with up to nine leaves. Each observation
   is weighted by the patient and binary class count raised to −0.6.
   Of 206 patients with usable features, every fourth sorted patient
   and all members of the previous evaluation set were excluded from
   tree fitting. Of 145 assigned to fitting, 140 contributed 711
   reference N and 5,804 other scored calls with agreeing labels at
   both tolerances. The risk cutoffs use all 206 patients, including
   fitting patients. The archived validation list denotes exclusion
   from tree fitting only. The 394 records remain development data.
3. Require valid morphology, QRS correlation above 0.965, usable
   pre-QRS scale, RR above 0.45 s and low upstream S and V scores.
   When at most 12 residual S calls remain, require local template
   stability above 0.8 or at least three similar nearby intervals.
   Six routes combine this sparse-history flag and the three states.
   Local dispersion and short-interval frequency lower the threshold,
   while concentrated S predictions raise it. Cap the adjustment at
   ±0.035. Scores are used for ranking and carry no probability claim.
4. On each route take the largest adjusted score for an eligible scored
   non-N at either tolerance, round up to a hundredth, add 0.02 and
   enforce a route floor. Disable unsupported routes. Unscored events
   are tracked separately. A sensitivity analysis includes them as
   adverse. Commit `97fa63c` froze the [initial model](results/regime-frozen.json)
   and first protocol before scoring.

## Safety and sensitivity

The initial adaptive rule made 106 confirmed development corrections
and six unscored switches. Holding the route limits fixed and removing
the local threshold adjustment gave 96 and four respectively. In mixed
records this comparison was 67 versus 65 confirmed corrections.

[Five patient folds](results/regime-stress.json) held each eligible
development patient out of the final classifier and its cutoff fitting
in turn. Earlier recovery stages remain fixed. The initial rule corrected
25 N but lost **13 true S across seven patients**. A fixed threshold
lost 14. Adding 0.05 to the adaptive limit still lost seven. These
refits show sensitivity to patient composition.

Commit `bee61b6` added a [guard](results/regime-guard.json) before
scoring the second screen. It raises each route limit to cover the
maximum adverse out-of-fold score with the same rounding and margin.
The six limits went from 0.75/0.82/0.85 and 0.50/0.50/0.60 to
0.77/0.91/0.93 and 0.80/0.59/0.60. Rejected proposals retain S
and receive a review flag. Replaying those same folds retained 15
confirmed corrections and two unscored changes, with zero lost S.
The guard used the folds for calibration, so this replay provides
no independent safety estimate.

## Independent mixed-patient screens

We excluded prior patients and duplicate waveform hashes. The
[first screen](../../configs/regime.json) considered 3,067 unused
Icentia11k s00 segments with at least 100 N and one S. Select 88
by short-long N events, 48 more by the preceding study's irregular
interval count and 32 more by S count. A short-long event uses 40–82%
of the median over 31 intervals followed by more than 90%. Use
annotations for sampling and evaluation only. Retain the existing
criterion of fewer than ten peaks per minute from the original
detector. These are selected sparse-detector cases.

Of 168 screened patients, 18 qualified. S recall stayed at 208/643,
N at 9,411/63,650 and V at 171/625. The initial model changed no
labels. Four of six false S passed eligibility but none passed the
threshold. This group informed the decision to run another screen.
The [second screen](../../configs/regime-repeat.json) used a separate
120 patients with 1–12 S, ranked first by early N (72) and then by
irregular intervals (48). Only this group was new to the guarded analysis.

### Guarded replication

Twenty-one of 120 patients qualified. Five patients contributed 18
eligible calls. The unguarded rule changed two calls, both matched
to N. The guard automatically changed one in p02741 (sample 899128)
and retained S for review on p08896 (sample 825397). Both samples
are at 360 Hz. No new unscored switch occurred. The comparison
below includes all 21 patients, including those with no eligible calls.

| Metric | Previous | Initial | Guarded |
| --- | ---: | ---: | ---: |
| Scored false S | 17 | 15 | 16 |
| S precision | 18/35 (51.43%) | 18/33 (54.55%) | 18/34 (52.94%) |
| S recall | 18/98 | 18/98 | 18/98 |
| N recall | 5,970/66,139 | 5,972/66,139 | 5,971/66,139 |
| V recall | 17/495 | 17/495 | 17/495 |

The observed recall values are low on this sparse-detector challenge.
There was no per-patient loss of correct S, N or V. The remaining
false S consist of six N and ten V. All ten V are in p00705.
An S-to-N change would still misclassify those V. Only one patient benefited.
Removing p02741 removes the independent gain. The paired patient
bootstrap interval for the precision change includes zero (0.00 to
9.03 percentage points, 10,000 draws). This is limited evidence
of transfer. The data do not establish reliable coverage across
patients or a guarantee of recall preservation.

Across both screens, the guarded replay changed one of 23 false S
in 39 patients. S recall remained 226/741, and precision went from
226/249 to 226/248. This pooled figure includes the first screen
that preceded the guard. It is descriptive only.

## Verification and reproduction

The [initial comparison](results/regime-results.json),
[rematching audit](results/regime-audit.csv),
[replication](results/regime-repeat.json) and
[guarded matrices and review flags](results/regime-guard-results.json)
separate the study stages. The [guarded event log](results/regime-guard-events.csv)
lists changed beats. Unscored events cover Q and unmatched calls
outside annotated intervals. The guard can only veto earlier changes.
The [raw replay](results/regime-replay.json) compares complete peak and
label timelines for four development patients and the two replication
patients with automatic or review decisions. Four historical INCART
controls retained 19 unresolved and 115 missed reference F, with zero
correct F. No Icentia reference F was present. F detection remains
unverified.

Rebuild [previous caches](high_variability_rhythm.md) first. Use an
unused output path for offline review. The review command consumes
one physical lead, uses future beats and takes no annotations.

```sh
uv run --locked python -m scripts.regime_train
uv run --locked python -m scripts.regime_report --development
uv run --locked --group deep python -m scripts.regime_data
uv run --locked python -m scripts.regime_report
uv run --locked python -m scripts.regime_audit
uv run --locked python -m scripts.regime_stress
uv run --locked python -m scripts.regime_guard
uv run --locked --group deep python -m scripts.regime_repeat
uv run --locked python -m scripts.regime_replication
uv run --locked python -m scripts.regime_guard_report
uv run --locked --group deep python -m scripts.regime_replay
uv run --locked python -m pytest -q tests/test_regime.py tests/test_regime_guard.py
uv run --locked --group deep python -m scripts.regime_review lead.csv --lead ECG --fs 250 --patient icentia-p01794 --output audit.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
