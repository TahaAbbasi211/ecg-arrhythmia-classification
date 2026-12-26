# Bayesian review with a patient-specific label budget

## Design

Reuse the [previous active review](active_learning.md) patient splits,
rankers, four meta-encoders, initial five review requests, and consensus
decision. The first 20% of detector candidates and a gap of three candidates
remain excluded from scoring. The denominator for each external arm is fixed
across methods. Preserve all earlier parent predictions when seeking additional
reviews. An answer can only affect predictions after the end of its review
window and three more detections. In particular, reviewed events in the
original suffix keep the parent prediction even when the answer reveals an F.

A retrospective feasibility check on SVDB motivated the later windows.
Only two patients had a valid F example in the initial prefix, and neither
had a scored F. Of 21 scored F, the parent predicted two F, two V and 17 N.
No prefix-only sampler requiring verified patient F can recover any of those
17 N decisions. This finding informed design before the external replay.

Start with five reviews, stopping when both N and F are confirmed. If either
is missing, consider ten successive windows of 6% of the detection count
through 80% of the record. Request at most one label per window, at most
15 total. Count every answer, including Q and unmatched X. Stop immediately
after obtaining both anchors. All scores use offline feature normalization.
The scheduler reads candidate scores only in the current window.

For each candidate the prior is Beta with mass 1.5 and mean equal to the
clipped initial F score. Update the two parameters using F and non-F labels
weighted by exp(12 times the similarity minus 12). Similarity combines the
lower of the two lead waveform cosines with weight 0.6 and learned cosine
with weight 0.4. This is a local fractional likelihood approximation.
Use the mutual information between a Bernoulli answer and its Beta rate,
plus 0.18 times posterior mean, with a novelty multiplier between 0.65 and 1.
When N is missing, prioritize prior N calls using half the posterior non-F
mean. Skip windows below the acquisition threshold. Scores are uncalibrated.

## Development selection

A pilot using the previous shape contrast of 0.05 lost one N at every
acquisition threshold. Raise contrast to 0.10 for later support and retain
the prior decision for prefix-only support. Evaluate six thresholds on
patient-disjoint development predictions. Minimize lost N and false changes,
then maximize patients helped, recoveries outside the largest contributor
and total recoveries. Break ties by fewer labels then larger threshold.
Require zero incorrect development changes. Keep the three-change cap.

The primary policy is adaptive. Controls use the initial prefix only,
fixed 5, 10 and 15 reviews there, moving windows without the acquisition
threshold, without morphology weighting, or with a Gini score instead of
the Bayesian update. All share the original five requests. The two
component controls modify only subsequent acquisition. Compare separately
with the preceding study's fixed 15-request sequence.

## Frozen evaluation

The selected acquisition threshold of 0.16 used 443 answers on 54 development
patients and recovered eight extra F from four patients without false changes.
Commit `5bddf45` fixed the primary policy before external scoring. On Long-Term
ECG it kept six additional F without false changes. The primary rule recovered
no F on SVDB and lost a correct N on the remaining LTSTDB arm. That failure
rules out the primary method under the protected-class criterion.

## Exploratory late confirmation

After inspecting errors we tested an alternative only for later support.
Keep the same questions and use the original contrast of 0.05, require at
least 0.90 F cosine in every encoder and require both F rankers to score
at least 0.5. This trades the stricter contrast criterion for independent
checks on representation and ranker scores. These choices used feedback
from external cases. The results are descriptive and need a new validation
cohort. Reference annotations simulate reviewers throughout.

| Arm | Patients | Answers | Mean | N and F verified | F before | F after | Patients helped |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | 54 | 443 | 8.20 | 17 | 66/472 | 73/472 | 3 |
| MIT-BIH strict | 21 | 152 | 7.24 | 4 | 122/284 | 126/284 | 2 |
| European ST-T | 79 | 835 | 10.57 | 7 | 65/320 | 68/320 | 1 |
| SVDB | 78 | 616 | 7.90 | 3 | 2/21 | 5/21 | 1 |
| Long-Term ECG | 7 | 63 | 9.00 | 6 | 1017/2511 | 1023/2511 | 2 |
| LTSTDB first | 80 | 562 | 7.03 | 3 | 0/3 | 0/3 | 0 |
| LTSTDB enriched | 32 | 216 | 6.75 | 21 | 19/60 | 19/60 | 0 |
| LTSTDB remaining | 19 | 116 | 6.11 | 16 | 195/403 | 196/403 | 1 |

Every patient used 5 to 15 answers. No new false F or losses in N, S or V
were observed with this follow-up. All paired 95% recall-difference intervals
from 2,000 patient bootstrap draws include zero. On SVDB the interval was
0 to 17.65 percentage points and on Long-Term ECG 0 to 0.37. The same patients
can appear across LTSTDB arms. The enriched and remaining arms use F counts
in window selection. Keep the arms separate. Patient identifiers separate
training and evaluation within each source, with no universal identity key.

SVDB precision rose from 3.23% to 7.69%. The three additional true positives
came from a single patient, record 873. The sixth request was detection 659.
Only detections 743 onward could change. The tool recovered detections 873,
1222 and 1465. Removing this patient removes the gain. At fixed five and
fifteen prefix reviews, the gain was zero even with Bayesian acquisition.

On Long-Term ECG the preceding 15-request consensus recovered seven F and
added three false F with 105 reviews. The adaptive policy saved 42 requests
and traded one recovery for avoiding all three new errors. Prior false F
remained at 1,524 before the V experiment below. Five reviews already produced
the same six recoveries for only 35 answers. The current fixed 15 control
using Bayesian acquisition recovered eight F and added two false F.
The remaining LTSTDB arm also traded recall for cost, with one recovery
compared with six in the earlier 15-request study.

On SVDB, dropping morphology weighting after the fifth answer required 676
reviews and using Gini scoring required 681. The combined method used 616.
On Long-Term ECG the corresponding counts were 66, 67 and 63. All three
gave the same F recovery totals with late confirmation on those two sources.
The observed advantage here is fewer reviews. European ST-T used four
more answers than its control without morphology weighting.

## Rechecking prior F calls

The second exploratory check uses the same answers and never revisits the
newly recovered F. Challenge an existing F only after the same cutoff, with
verified V and N examples from that patient. A strict pilot with ranker
scores at most 0.05, two-lead waveform cosine at least 0.98 and encoder
cosines at least 0.90 changed nothing. After inspecting the errors we tested
the previous 0.90 shape and 0.60 encoder thresholds with both F scores at
most 0.5. Require a shape advantage of 0.05 and a margin of 0.10 in every
encoder against all verified N and F exemplars. Match the same verified V
on both leads and across encoders. Limit corrections to ten per patient.

On Long-Term ECG the rule changed 24 original false F to correct V in five
of seven patients, with contributions of 10, 1, 1, 10 and 2. The two largest
contributors account for 20 of the 24. No true F was removed. The rule also
corrected one V in development and one in the remaining LTSTDB arm. Other
sources had no changes. The final model preserved or improved N, S and V
metrics in this retrospective replay. Results are exploratory. Keep the
production classifier unchanged pending replication on previously unused
patients with reviewer-confirmed annotations.

| Long-Term ECG | Answers | F true positives | F false positives | F precision | F recall |
|---|---:|---:|---:|---:|---:|
| Parent | 0 | 1017 | 1524 | 40.02% | 40.50% |
| Earlier fixed 15 | 105 | 1024 | 1527 | 40.14% | 40.78% |
| Adaptive with late confirmation | 63 | 1023 | 1524 | 40.16% | 40.74% |
| Same answers with V correction | 63 | 1023 | 1500 | 40.55% | 40.74% |

The final V recall rose from 88.95% to 89.00%. Twenty-four fewer false F
correspond to a 1.57% relative reduction against the parent. See the
[per-patient changes](results/bal-v-ltdb.json) and
[SVDB replay](results/bal-follow-svdb.json).

## Reproduction

The audit works from archived reports. It checks annotation order, budgets,
gap boundaries, changes by patient and truth class, paired intervals and
the reconciliation with the historical event matrices.

```sh
uv run --locked python -m scripts.bal_report
```

Regenerate in a separate checkout after preparing the caches and frozen
rankers from [active learning](active_learning.md#reproduction-and-review).
Development uses held-out ranker predictions throughout. Cached ranker
scores are computed without labels and checked against hashed manifests.

```sh
uv run --locked --group deep python -m scripts.bal_cache development mitdb edb svdb ltdb ltstdb
uv run --locked --group deep python -m scripts.bal_study freeze
uv run --locked --group deep python -m scripts.bal_study mitdb edb svdb ltdb ltstdb
uv run --locked --group deep python -m scripts.bal_study --follow development mitdb edb svdb ltdb ltstdb
uv run --locked --group deep python -m scripts.bal_ventricular development mitdb edb svdb ltdb ltstdb
```

For offline research on one two-lead recording in mV, use the actual sample
rate. The adaptive option includes both exploratory checks.

```sh
uv run --locked --group deep python -m scripts.vft_review input.csv --column lead1 --second-column lead2 --fs 128 --adaptive-budget --output step0.csv
uv run --locked --group deep python -m scripts.vft_review input.csv --column lead1 --second-column lead2 --fs 128 --adaptive-budget --support verified.csv --output step1.csv
```

Append one answer per requested peak using the header `peak_360hz,label`
and labels N, S, V, F, Q or X. Use the resampled index where
`request_review=1`. Re-run in the same order with a new output filename
until the tool stops requesting labels. The `adaptive_decision` column is
blank while waiting. Earlier scored rows keep their parent predictions.
A replay of SVDB 873 matched all six questions and the three changes on
1,682 detections. No new weights or raw signals are distributed.
