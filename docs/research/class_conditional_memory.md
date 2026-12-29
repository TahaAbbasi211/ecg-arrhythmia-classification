# Class calibration, patient morphology memory and counterfactual costs

**Decision.** Keep this layer in research. A separate experimental
override recovered three additional S in 852. The primary cost rule
vetoed those changes. The first policy made four incorrect changes
on new data. The revision removed these in replay, then abstained
on every candidate in the independent follow-up.

## Follow-up results

| Sample | Records or groups with errors / total | S→V before | S→V after primary rule | Groups helped | Incorrect changes |
|---|---:|---:|---:|---:|---:|
| SVDB 852 | 1/1 | 36 | 36 | 0 | 0 |
| Previously held | 50/222 | 442 | 435 | 2 | 0 |
| MGH/MF 1, adaptation | 25/37 | 678 | 665 | 2 | 0 |
| MGH/MF 2, replay | 16/38 | 454 | 447 | 2 | 0 |
| MGH/MF 3, revised after inspection | 20/40 | 79 | 78 | 1 | 0 |
| MGH/MF 4, independent follow-up | 2/30 | 3 | 3 | 0 | 0 |

These are paired counts at 100 ms. The same changed beats matched S at
150 ms. In the revised primary policy, six previously held recoveries
came from s3077 and one from SVDB 892. The third sample recovery came
from mgh036. The revised policy retained all seven recoveries on sample
two. Neither the primary nor the experimental output showed a measured
loss of N or F performance or V recall in any evaluated window at either
tolerance. Loosening the revised primary gates by 0.025 introduced six
errors in the original archive, including two true V, and two errors on
sample three.

Only sample four was unseen during the revision. It contained 1,243
candidates. Two eligible errors occurred in mgh188 and one in mgh221.
No automatic correction passed. With so few errors, this test gives
little information on ability to recover S. Active generalization
remains unconfirmed.

## Individual calibration

Mean S Brier score / ten-bin expected calibration error, equally
weighted over groups with candidates. Lower values are better.

| Sample | Previous mixture | Without memory | Memory before scaling | Memory after scaling |
|---|---:|---:|---:|---:|
| 852 | .43949 / .46730 | .47579 / .50172 | .48092 / .49445 | .45202 / .47392 |
| Previously held (176) | .03445 / .06615 | .03854 / .06912 | .03665 / .05080 | .03765 / .06789 |
| MGH/MF 2 (37) | .07324 / .11311 | .07079 / .09959 | .07717 / .09006 | .07025 / .09669 |
| MGH/MF 3 (38) | .07597 / .13952 | .07930 / .13286 | .07049 / .08996 | .07761 / .12847 |
| MGH/MF 4 (28) | .02642 / .10734 | .05197 / .12758 | .03242 / .06862 | .04714 / .11988 |

On sample four the paired patient bootstrap interval for change in
Brier score from the previous mixture was [+0.00061, +0.04970] and
the ECE interval was [−0.01218, +0.04573] (95%, 10,000 draws, seed 37).
The bank helped compared with its matched ablation. The complete
calibrator worsened Brier relative to the preceding mixture. On sample
three, scaling reduced V Brier from .14241 to .12600 overall, but V
Brier in the eight V-enriched controls rose from .05347 to .05865.
The next experiment should assess calibration under changing class
prevalence and use a separate cohort with more verified S→V events.

## Question and evaluation order

Can we identify reference S beats among the remaining V predictions
from the [selective expert study](selective_experts.md)? All results
are research replays of complete recordings. No production model,
web application or deployment assets were changed.

1. Commit `7723764` reserved a [third sample](../../configs/ccm-mgh.json)
   from the [MGH/MF Waveform Database](https://physionet.org/content/mghdb/1.0.0/).
   Among the remaining 169 records we took the 32 with the most S
   labels and eight other V-enriched controls.
2. Commit `fe7ac93` fixed the [model and roles](results/ccm-frozen.json).
   Training, calibration and threshold estimation used the previous
   specialist splits, including the first MGH sample. We kept the second
   sample outside those splits. It was available for retrospective analysis.
3. Commit `c3b0177` fixed the first cost-based policy and the separate
   exploratory memory override before scoring sample three.
4. Commit `6180b11` archived a failed external evaluation and reserved
   [sample four](../../configs/ccm-repeat.json) by the same procedure,
   taking 24 S-enriched and six V-enriched records. Commit `2ede80c`
   fixed the follow-up policy before scoring those recordings.

The screens use project-mapped S (A, a, J and S) and V (V and E)
counts with ties broken by record ID. Both screens exclude the pilot
and previously selected waveforms by SHA-256. All 70 new records had
two eligible channels. The pipeline prefers lead II when available.
The mgh061 header reported zero length. A temporary copy derived
1,622,160 frames from the 19,465,920-byte packed file and verified both
selected digital channel checksums against the original header.
Record identifiers serve as patient proxies. We cannot verify identity
across de-identified sources or exclude every partial overlap by hash.
Published annotations may contain errors and have no further clinical
adjudication here. These enriched samples cannot establish prevalence.

## Memory and class calibration

The memory belongs to a single recording interval. Each candidate
retrieves up to 12 **other** candidates using scaled two-lead waveform
descriptors and normalized coupling and return intervals. The QRS
region carries more weight than the preceding and following regions.
The memory summarizes neighbour scores, vote dispersion, waveform
similarity and support from provisional S anchors. These anchors are
automatic changes made by the preceding layer. They are never treated
as verified reference labels. There is no recursive write-back and no
cross-patient memory. Inference uses past and future context.

A regularized six-way logistic model estimates N, S, V, F, Q and
unmatched outcomes. Patient weights cap contributions at 128 equivalent
beats. The classifier used 107 contributing fit groups. Separate
positive logit slopes and offsets for each class were estimated from
49 other contributing groups. We fit the same model without the bank
as an ablation. A separate set of 49 risk groups, 45 with candidates,
supplied maxima of estimated savings on non-S beats. The initial
threshold is the maximum across groups, floored at 0.5. It was
0.95651 with memory and 0.96361 without it.

## Counterfactual evaluation

For each retained V candidate we evaluate both possible actions on
the same beat. Research loss units are chosen for this experiment.

| Action | N | S | V | F | Q | Unmatched |
|---|---:|---:|---:|---:|---:|---:|
| Keep V | 1 | 1 | 0 | 1 | 1 | 1 |
| Change to S | 2 | 0 | 4 | 3 | 2 | 2 |

Expected saving equals the posterior-weighted cost of keeping V minus
the cost of changing it. The paired evaluation then looks up the
observed loss difference using the published reference. Both losses
are computable from one reference, so no propensity model is needed.
These are classification costs. They do not measure clinical outcomes.
The fourfold cost for losing V and other penalties are design choices.
Reference matching uses 100 and 150 ms tolerances on unchanged peaks,
with misses, extra calls and changes outside coverage accounted for.

The first policy required short coupling, adequate memory density and
a V posterior below 0.01. It allowed a lower threshold of 0.90 with
additional neighbour and return-interval support. The follow-up vetoes
highly redundant neighbours (density at least 0.80) unless temporal
support exceeds 0.50. It also examines pairs of short intervals with
a joint morphology and timing S vote above 0.40, density above 0.20,
V probability below 0.025 and estimated saving above 0.50. Every
primary change requires a positive estimated saving.

## First external failure

The simple patient maximum made three incorrect N changes on the
previously held groups. The first corroborated rule removed these
and recovered 19 S, all from s3077. It also recovered seven S on
sample two, six from mgh041 and one from mgh120.

On sample three, 20 of the 40 records contained 79 S beats called V.
There were 4,243 candidates including 76 of the errors. The model
predicted a total saving of +3.83 on four changes. The observed saving
was **−4**. All four reference N beats in mgh019 went from one wrong
label (V) to another (S). S precision fell from 26.67% to 26.53%.
This failure is visible in the per-class counts even though no true
V was lost. All four had highly redundant neighbours and weak timing
support. This motivated the density veto. The follow-up on sample
three must therefore be interpreted as retrospective.

Using positive estimated savings alone would have recovered seven S
at a cost of 92 incorrect changes. Removing the bank and using the
corresponding initial threshold made one incorrect change. Thus a
positive model estimate or a stricter threshold alone was insufficient.

## Separate SVDB 852 analysis

The primary rule leaves all **36** errors in place. The automatic
experimental override uses an earlier S anchor, a short coupling
interval followed by a pause and at least 60 similar S predictions
outnumbering V by more than three to one. The three matches below
occurred in the repeatedly inspected 852 recording.

| Peak at 360 Hz | Estimated S | Estimated V | Reference |
|---:|---:|---:|---|
| 52,562 | .139 | .744 | S |
| 130,276 | .092 | .825 | S |
| 225,967 | .115 | .801 | S |

Applying this override retrospectively reduces errors to **33** and
raises S recall from 71.03% to 71.96%. Its estimated saving was
−9.43 units versus +3 observed. The large disagreement, reliance on
previous automatic anchors and repeated inspection all argue for
keeping these cases visible for review. The previous five review
matches and four earlier automatic changes are already accounted for
in the comparator. These three beats are additional.

## Reproduction

Start from the prior study caches. Use a scratch checkout with locked
dependencies. Keep signals, caches and audit CSV files local.

```sh
uv run --locked python -m scripts.ccm_mgh
uv run --locked --group deep python -m scripts.ccm_external
uv run --locked python -m scripts.ccm_cache
uv run --locked python -m scripts.ccm_train
uv run --locked python -m scripts.ccm_report
uv run --locked --group deep python -m scripts.ccm_repeat
uv run --locked python -m scripts.ccm_followup
uv run --locked python -m pytest -q tests/test_ccm.py
uv run --locked --group deep python -m scripts.ccm_review signal.csv --leads A B --fs 128 --patient svdb-852 --output audit.csv
```

The CSV requires the actual sampling rate, two ECG columns and a
canonical patient ID. It separates the primary research decision
from the experimental override. Direct replay matched all 2,670
positions and prior labels, plus scores, costs and routes on all
80 candidates in 852.

Review the first [paired archive](results/ccm-records.json) and
[summary](results/ccm-summary.json) alongside the
[follow-up archive](results/ccm-followup-records.json) and
[follow-up summary](results/ccm-followup.json).

Data credit goes to Welch JP, Ford PJ, Teplick RS and Rubsamen RM,
J Clinical Monitoring 7(1), 96–97 (1991), [MGH/MF Waveform Database](https://physionet.org/content/mghdb/1.0.0/),
and Pollard et al., [PhysioNet as a global platform for biomedical research](https://doi.org/10.1038/s44360-026-00096-z),
Nature Health (2026).
