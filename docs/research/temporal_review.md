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
