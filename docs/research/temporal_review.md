# Temporal review of residual fusion calls

## Locked test plan

Compare with [Bayesian adaptive review including V correction](bayesian_review.md).
Only reconsider original F predictions that still stand after review. Preserve
all previous changes, all non-F decisions and the same cutoff after the last
review window. No additional annotation requests. Use the same event matching,
missed references, unmatched detections and original 20% prefix plus three
detections excluded from scoring. The denominator stays fixed across methods.

Two cohorts were selected by identifier before scoring. The project had not
evaluated these recordings. The source identifiers cannot establish unique
patients across databases. Report by record and source, never pool them.

* [MIT-BIH ST Change Database 1.0.0](https://physionet.org/content/stdb/1.0.0/)
  covers 28 records. Use up to the first 30 minutes per record at 360 Hz.
  Ten single-lead recordings retain the comparator because the second lead
  is unavailable. Credit Paul Albrecht, *S-T segment characterization for
  long-term automated ECG analysis*, MIT, 1983.
* [Long Term AF Database 1.0.0](https://physionet.org/content/ltafdb/1.0.0/)
  contributes the first hour of the first 12 identifiers in lexical order
  after excluding all 12 records in the project's existing manifest.
  Use the reviewed atr annotations by MEDICALgorithmics Ltd, Warsaw,
  coordinated by Michal Tadeusiak. Credit Petrutiu, Sahakian and Swiryn,
  *Europace* 9, 466–470 (2007).

Both PhysioNet sources use the Open Data Commons Attribution License v1.0.
See the source pages for attribution and the [pinned file hashes](../../configs/temporal-external.json).
Only label-free features and acquisition metadata were inspected before locking
the evaluation. The original reviewer simulation can see the labels it requests.
Never use a later scored label to select a threshold. When F support is zero,
describe false alarms against the available annotations and leave recall undefined.

## Modeling and selection

The logistic models use current-beat evidence, the first two moments of the
RR ratio and class frequencies over the preceding 12 and 96 detections, and
patient-specific N, V and F templates. Each template uses up to 16 preceding
reliable examples in 256 detections with exponential decay over 64 detections.
Compare both lead shapes and four learned representations. Compute templates
from the original predictions only. The temporal features look backwards,
but the upstream ECG features still use offline block statistics.

Use archived out-of-fold features for 54 development patients. Only 17
contributed eligible original F predictions. Fit three one-vs-rest logistic
models with equal total weight per contributing patient. Fit nonnegative-slope
sigmoid calibration on inner held-out logits. Exclude the outer patient fold
from both the temporal model and its calibrator. Earlier feature models remain
fixed. Measure Brier score and ten-bin ECE for F among eligible candidates.

Search 1,440 operating points with four-fold development predictions.
Keep changes only when all are correct. Maximize contributing patients,
then correct changes outside the largest contributor and total corrections.
The initial model corrected seven development calls in two patients but
harmed V precision and removed true F in historical replays. We used those
previously inspected cohorts to choose an additional verified-example check.
Historical scores therefore describe model selection.

Lock the final policy before scoring either new cohort. Require calibrated
target score at least 0.35 and F score at most 0.40, at least three template
examples, two-lead cosine 0.90, minimum encoder cosine 0.50 and a waveform
advantage of 0.05 over the other non-F template. Require a reviewed target
example with both-lead cosine at least 0.85 and minimum encoder cosine 0.30,
at least as close in waveform as other reviewed classes, with both F rankers
at most 0.75. Cap changes at three per patient to limit concentration. The
primary configuration is final_full. Archive all controls, including failures.
Require no loss of F true positives or N, S and V precision, recall and F1.
Report the effect after removing the largest contributor and 2,000 paired
bootstrap draws of record or patient counts. No production change.

## Revised policy and second holdout

The full calibration rule in commit `6b4bfe2` made zero changes across
40 new recordings. In contrast, the matched raw-score control removed two
false F on ST Change and four on Long Term AF. The fitted N calibration
slope of 0.134 compressed the N scores. We therefore kept the raw target
ranking and now use calibrated F risk only as an additional veto. Both
raw and calibrated F scores must be at most 0.40. No refitting or threshold
search was performed. The revised method is `final_risk`. Its results on
these first 40 recordings are exploratory.

The next 16 previously unused Long Term AF identifiers in lexical order
form a separate [confirmation sample](../../configs/temporal-confirmation.json).
Use the same first-hour window and paired protocol. The
[annotation tables](https://physionet.org/content/ltafdb/1.0.0/tables.shtml)
list N, V, A and Q. They provide no reference F class. This tests reduction
of F alarms against those annotations and any loss in protected metrics.
It cannot estimate F sensitivity or establish that a clinician would agree
with every reassignment. Report outcomes even if the primary result is null.

## Replays after revising the veto

Compare with the preceding Bayesian policy, including all its review costs
and corrections. The first 40 recordings are now part of model development.
A decrease counts only calls that were false F before the switch. The
audit separately checks correctness of the new class. The following
corrections all agreed with the available beat annotations.

| Source | False F before | False F after | Records or patients helped | Corrections outside largest contributor |
|---|---:|---:|---:|---:|
| Development | 145 | 142 | 1 | 0 |
| MIT-BIH strict | 68 | 65 | 1 | 0 |
| European ST-T | 486 | 473 | 6 | 10 |
| SVDB | 60 | 59 | 1 | 0 |
| Long-Term ECG | 1500 | 1486 | 6 | 11 |
| LTSTDB first | 28 | 26 | 2 | 1 |
| LTSTDB enriched | 13 | 13 | 0 | 0 |
| LTSTDB remaining | 217 | 213 | 2 | 1 |
| ST Change | 31 | 29 | 1 | 0 |
| Long Term AF, first group | 120 | 116 | 2 | 1 |

Do not sum LTSTDB arms. They share patients and the two later arms use
F counts in window selection. Patient groups in other sources reflect
project identifiers. Offline blocks within a patient are concatenated
in record order, which does not guarantee chronological order across records.

On Long-Term ECG seven corrections went to N and seven to V. F precision
increased from 40.55% to 40.77% at unchanged recall of 1023/2511. The
largest contributor accounted for 3/14 corrections, compared with 10/14
for the looser verified variant before the revised veto and cap. The
corresponding 95% resampling interval for the revised reduction was 8
to 19 fewer false calls across seven resampled patient groups. This is
descriptive given the selection process. European ST-T retained 10 of 13
corrections after removing the largest contributor. Benefits remain confined
to one patient in SVDB and MIT-BIH. No additional reviewer answers were used.

### What the controls show

The calibrated F score alone did not consistently outperform the uncalibrated
model. Brier scores for the raw and revised risk scores were 0.1974 and
0.1931 in development, 0.3375 and 0.3345 on Long-Term ECG, and 0.0269 and
0.0470 on the first Long Term AF group. Brier and ten-bin expected calibration
error describe residual eligible F predictions only. The maximum of two
scores serves as a conservative decision statistic. Its interpretation as
a probability has not been validated.

On Long-Term ECG the initial fully calibrated policy corrected seven calls
in three patients, compared with three in one patient for static prototypes.
The matched control dropping temporal context also corrected seven. Removing
the largest training contributor left five corrections. The raw-score control
and the revised policy both corrected 14. In European ST-T the revised veto
blocked two correct changes made by the raw control. These observations do
not establish a separate benefit from every component. All control results,
including changes that would degrade protected metrics, are archived.
The no-prototype control removes prototype features from the classifier
while retaining the common morphology checks at decision time.

## Independent result for the revised veto

Commit `acc0afa` locked the revised policy and the 16-record manifest.
In the [second Long Term AF sample](results/tcp-ltafdb2.json), 184
simulated answers covered 16 recordings with 82,525 detections before
partitioning. The scored suffixes contained 59,342 N, 769 S and 715 V
references. Among 33 F alarms only five were eligible for temporal
review after applying the timing, lead quality and original-call criteria.
The model changed none. All 33 alarms remained. Precision, recall and F1
were unchanged for N, S and V in every record. The raw and revised risk
Brier scores on the five candidates were 0.0380 and 0.0737.

This independent sample did not confirm a reduction in false alarms.
It also cannot establish preservation of F sensitivity. There were no
reference F events in any of the three newly evaluated arms. An evaluation
with explicit fusion annotations across more patients is needed before
using this method outside offline research. No production model was updated.

## Reproduction

The archived audit reads aggregate and record-level reports without signals,
model checkpoints or PyTorch.

```sh
uv run --locked python -m scripts.tcp_report
```

For full regeneration use a separate checkout with the
[Bayesian review inputs](bayesian_review.md#reproduction) and its local
research checkpoints. Downloads require access to PhysioNet. Only the
explicit acquisition commands download records, which stay outside Git.
Fetch both cohorts before feature extraction.

```sh
uv run --locked --group deep python -m scripts.tcp_fetch
uv run --locked --group deep python -m scripts.tcp_fetch --additional
uv run --locked --group deep python -m scripts.tcp_external stdb ltafdb ltafdb2
uv run --locked --group deep python -m scripts.tcp_train
uv run --locked --group deep python -m scripts.tcp_study mitdb edb svdb ltdb ltstdb
uv run --locked --group deep python -m scripts.tcp_study stdb ltafdb ltafdb2
uv run --locked python -m scripts.tcp_report
```

For single-record offline review, use two synchronized columns in mV and the
source sample rate. The temporal flag activates the Bayesian review workflow.
The command uses the revised F veto. Select a fresh output name at each step.

```sh
uv run --locked --group deep python -m scripts.vft_review input.csv --column lead1 --second-column lead2 --fs 360 --temporal-review --output step0.csv
uv run --locked --group deep python -m scripts.vft_review input.csv --column lead1 --second-column lead2 --fs 360 --temporal-review --support verified.csv --output step1.csv
```

Append one verified answer per request in the format `peak_360hz,label`.
Use the resampled index where `request_review=1` and labels N, S, V, F,
Q or X. Repeat until no new request appears. The `temporal_decision` column
stays blank until the sequence finishes. A replay of ST Change 327 matched
both corrections on 1,656 detection rows using 15 answers.
