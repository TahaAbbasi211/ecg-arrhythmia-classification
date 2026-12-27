# Conservative review under a fixed reading budget

**Research decision.** The conservative policy saved three of 499 reads
(0.6%) while retaining 84 additional F in the same 30 patients or records.
An exploratory rule saved seven (1.4%). Both savings came entirely from
SVDB. These small differences depend on the replay and its correct labels.
Reader mistakes affected both the current decision and the next query.
The automatic classifier and earlier review defaults remain unchanged.

## Direct replay

Use the eight previously examined cohorts from the [contextual bandit
study](bandit_review.md). Each budget equals the number of reads actually
used by Economy in that cohort. No credit transfers between cohorts. The
first two opportunities per active patient retain priority. Each reported
recovery requires its own explicit F answer at a detected peak. These are
additional true F relative to automatic decisions, excluding cases already
correct. They are not measurements of clinician time or autonomous recall.

| Queue | Reads | Additional F | Records with recoveries | Prior beneficiaries lost |
|---|---:|---:|---:|---:|
| Economy | 499 | 84 | 30 | 0 |
| Conservative | 496 | 84 | 30 | 0 |
| Strict | 499 | 84 | 30 | 0 |
| Tail | 495 | 84 | 30 | 0 |
| Compact | 493 | 84 | 29 | 1 |
| Without protected histories | 482 | 83 | 29 | 1 |
| Without uncertainty margin | 475 | 85 | 27 | 3 |
| Without priority adjustment | 496 | 84 | 30 | 0 |
| Repeated negatives, exploratory | 492 | 84 | 30 | 0 |

All 149 records received at least two queries in the perfect-answer replay.
Compact lost the hit on e0411. Removing the uncertainty margin lost 806,
e0203 and e0411 even though the total F count increased. Removing the
priority adjustment did not change the main totals. There is no evidence
here that the adjustment itself improved them.

| Cohort | Economy reads | Conservative reads | F recovered by each | Benefiting records |
|---|---:|---:|---:|---:|
| SVDB | 223 | 220 | 9 | 5 |
| Strict MIT-BIH DS2 | 75 | 75 | 14 | 4 |
| Long-Term ECG | 48 | 48 | 26 | 3 |
| NSRDB trimmed | 9 | 9 | 3 | 2 |
| Long Term AF | 45 | 45 | 0 | 0 |
| SLPDB | 5 | 5 | 2 | 1 |
| European ST-T | 47 | 47 | 15 | 8 |
| Leipzig | 47 | 47 | 15 | 7 |

These are reused, training-disjoint cohorts. European ST-T and Leipzig
are enriched for reference F. We cannot link patient identifiers globally.
Correct verification preserved N, S and V metrics by construction. Real
errors can invalidate that protection.

## Conservative contextual bandit and allocation

[Commit 26c57c6](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/26c57c6)
fixed the primary policy, eight cost ceilings, four randomized evaluation
arms and error scenarios before replay. The model inherits Economy's
patient-local contextual UCB ranking. It adds a stop action and a
risk adjustment to the shared allocation priority.

* Use four held-out development partitions of 54 patients. Within each
  partition train a ridge model on complete Economy histories from the
  other patients using that partition's expert settings. Refit on
  out-of-fold histories for evaluation. Each state includes the proposed
  beat features, allocation priority, review count, prior responses,
  disagreement, referral and recording-length indicators.
* Predict the remaining value of continuing the patient queue, counting
  each future F once and the first recovery for that patient an extra
  time. Two other regression targets predict immediate F and immediate
  first recovery. The ridge penalty is four. Add the residual RMS times
  the square root of ridge leverage to the estimated remaining value,
  floored at zero before adding the margin. This upper estimate is a
  heuristic. It provides no statistical or clinical safety guarantee.
* Compare stopping with continuing the baseline after two reads.
  Stop only when the upper estimate falls below 0.6. Keep the Economy
  candidate when the history includes F, Q or an N/V conflict, or
  when the last candidate index reaches 20,000. Increase shared priority
  by 0.05 times the smaller of one and the upper estimate. Only observed
  replies update the patient history.
* Select the least costly of 33 [settings](results/cr-frozen.json) that
  retain every development hit and beneficiary. Break ties in favor
  of the larger uncertainty multiplier and then smaller threshold.
  The development comparison used complete patient queues without a
  shared ceiling. It found 36 in 11 patients in 203 versus 204 reads.
* Strict halves the threshold. Compact multiplies it by 1.5. Tail allows
  stopping after earlier hits if the last answer was negative and the
  pending action is an original seed on a shorter record. After inspecting
  replay failures we tried stopping additional repeated negative checks
  below 1.5 when the same class recurs. This exploratory mode requires
  fresh validation.

## Sequential doubly robust evaluation

The historical deterministic queues lack randomized assignment
probabilities. The [replay archive](results/cr-summary.json) therefore
contains a **simulated** logger with known support on the four frozen
policy trajectories. Draw one policy for each cohort episode with
probabilities 0.30 Economy, 0.30 Conservative, 0.20 Compact and 0.20
Tail. Draw 256 episodes per cohort with fixed references. Only these
four policies have guaranteed support under this design.

At each step retain the policies consistent with the observed prefix.
The next action's propensity is the fraction of surviving probability
mass that chooses that patient and peak, including an explicit stop.
A shared prefix has propensity one until policies diverge. For a
deterministic target, multiply inverse conditional propensities until
the first difference, then give later corrections zero weight. The
largest cumulative weight was five. The direct model uses current
predictions and the remaining budget times the development reward rate.
For read count it assumes every remaining slot will be spent. At stop
its continuation value is zero.

Start at the predicted target value. Add the weighted temporal differences
of observed reward plus next predicted value minus current predicted value.
The reward vector counts reads, true F and first F per patient. At a
divergence the next prediction uses only the common observed history and
the target's proposed action. No unrequested answer enters this prediction.
The code also evaluates per-decision inverse propensity weighting (IPS)
and integrates both estimators over the exact mixture to check them
against direct replay.

| Target | Direct reads / F / patients | Sample DR reads / F / patients |
|---|---|---|
| Economy | 499 / 84 / 30 | 499.00 / 84.69 / 29.92 |
| Conservative | 496 / 84 / 30 | 496.07 / 83.65 / 30.01 |
| Compact | 493 / 84 / 29 | 493.14 / 83.97 / 29.04 |
| Tail | 495 / 84 / 30 | 494.55 / 83.53 / 29.98 |

The archive lists DR first and IPS second. For Conservative, Monte Carlo
standard errors across independent cohort draws were 0.29 reads, 1.12 F
and 0.30 patients. IPS had a lower F standard error (0.81) and higher
cost error (8.45). The exact mixtures agree with replay by design.
This checks estimator implementation on fixed trajectories. It supplies
no independent evidence of generalization or real reviewer performance.

## Reader-error stress tests

The [simulation results](results/cr-noise.json) use 256 paired runs per
scenario. Each patient and beat has common random draws across strategies.
Rerun the whole queue after each reply, including stopping and allocation.
Under a miss, the reader returns the original N or V where applicable and
V otherwise. Non-F includes extra detections. Q remains excluded. Other
types of label confusion, prevalence shifts and reviewer fatigue are
outside this simulation. All error rates are hypothetical.

These means count additional true F, additional false F and records
with at least one true recovery across all eight cohorts. The scenario
rates give the chance of missing a true F and the chance of calling a
non-F beat F. Each second read costs one of the original slots. We
added the selective variant after inspecting the first single and
double reading results.

| Error scenario | Confirmation policy | Reads | True F | False F | Records helped |
|---|---|---:|---:|---:|---:|
| Perfect | Single | 496 | 84 | 0 | 30 |
| Perfect | Second read for N/V changes | 499 | 66 | 0 | 30 |
| Perfect | Second read for every F | 499 | 53 | 0 | 29 |
| Mild, 5% / 0.5% | Single | 495.81 | 78.16 | 1.87 | 28.62 |
| Mild, 5% / 0.5% | Second read for N/V changes | 498.63 | 60.05 | 0.72 | 27.90 |
| Mild, 5% / 0.5% | Second read for every F | 498.91 | 47.54 | 0.01 | 26.50 |
| Moderate, 10% / 2% | Single | 495.80 | 71.71 | 7.86 | 27.11 |
| Moderate, 10% / 2% | Second read for N/V changes | 498.00 | 53.37 | 2.79 | 25.60 |
| Moderate, 10% / 2% | Second read for every F | 498.54 | 41.34 | 0.14 | 23.65 |
| Moderate, correlated | Second read for N/V changes | 498.22 | 54.91 | 5.16 | 26.20 |
| Moderate, correlated | Second read for every F | 498.75 | 43.82 | 3.70 | 24.66 |
| Stress, 20% / 5% | Single | 493.38 | 58.63 | 20.45 | 24.15 |
| Stress, 20% / 5% | Second read for N/V changes | 495.78 | 42.20 | 7.31 | 21.51 |
| Stress, 20% / 5% | Second read for every F | 496.39 | 31.32 | 0.87 | 18.91 |

The moderate single-reader scenario introduced at least one false F in
all 256 runs. Its false F count ranged from 3 to 13 across the central
95% of draws. On average, 3.40 previously correct N and 0.92 correct V
were changed in error. Selective independent confirmation reduced those
losses to 0.055 and 0.031. The remaining false F also include prior
referrals, X calls and extra detections. No previous S is eligible for
reclassification. Double confirmation of all F still produced at least
one false F in 12.9% of moderate independent runs and 98.0% of correlated
runs. These results do not support assuming error-free confirmation.

For a double read, the second answer is requested only after F and
counts against the same budget. Two F replies are necessary to change
the decision. Disagreement returns Q to the policy and leaves the prior
decision intact. If the first F consumes the last slot it stays unconfirmed.
In the correlated scenario, the second read copies the first with
probability 0.5 and otherwise draws independently. Intervals in the
archive are empirical 2.5th and 97.5th percentiles over error draws,
conditional on these records. They do not measure clinical uncertainty.

## Reproduction and offline use

Replay from the versioned derived graphs and model parameters. For
refitting, first prepare the [parent development caches](bandit_review.md#reproduction-and-offline-batch-review)
in a separate checkout and run `uv run --locked python -m scripts.cr_freeze`.

```sh
uv run --locked python -m scripts.cr_report
uv run --locked python -m scripts.cr_noise
uv run --locked python -m pytest -q tests/test_conservative_review.py
```

The optional research command accepts the [same batch CSV](bandit_review.md#reproduction-and-offline-batch-review).
Use one pseudonym and recording per patient. Keep inputs, leads, sample
rates, budget, mode and confirmation flags fixed. The default here is
conservative single reading. Other modes are economy, tail and redundant.
Choose `--confirm` for every proposed F or `--confirm-protected` for N/V
changes only.

```sh
uv run --locked --group deep python -m scripts.cr_review batch.csv --budget 6 --confirm --output first.csv
uv run --locked --group deep python -m scripts.cr_review batch.csv --budget 6 --confirm --answers answers.csv --output next.csv
```

For the row with nonzero `request_read`, append the patient, peak,
requested read number and verified NSVFQX label to a separate CSV headed
`patient,peak_360hz,read,label`. Resubmit the entire history in order
with a new output filename. Stop when no read is pending. The output
contains both answers for audit. The software does not authenticate
readers or blind them to each other. Arrange independent review separately.
Check the input identity and keep all files local.
