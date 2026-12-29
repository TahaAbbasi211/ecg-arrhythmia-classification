# Hierarchical calibration and abstention on residual V calls

**Research only.** Automatic corrections helped three previously studied
groups. The rule abstained on every candidate in 852 and in the new
external data. The production model remains unchanged.

## What changed

The table uses 100 ms matching. Eligible errors are reference S beats
among the residual V candidates before applying the new rule.

| Group | Groups with S→V / total | S→V before | Eligible errors | S→V after automatic corrections | Incorrect changes |
|---|---:|---:|---:|---:|---:|
| SVDB 852 | 1/1 | 40 | 40 | 40 | 0 |
| Previously held | 50/222 | 460 | 448 | 450 | 0 |
| Previously held excluding s3077 | 49/221 | 364 | 353 | 362 | 0 |
| External MGH/MF | 25/37 | 695 | 644 | 695 | 0 |
| External with alternative annotations | 25/37 | 692 | 641 | 692 | 0 |

The rows overlap. The original locked rule recovered six S, all in
s3077. The additional route recovered two more there and one each in
af-03 and af-100. Held S precision increased from 0.52277 to 0.52302
and recall from 0.54427 to 0.54482. There were no observed automatic
losses for N, V or F in any evaluated window or group at either
tolerance. At 150 ms, external S→V stayed at 714. External F recall
was zero at 100 ms on 320 references. Unchanged performance here
reflects complete abstention and gives no evidence of active safety.

**852.** The 84 candidates contained 40 S, 36 N and eight V.
The only two posterior means above 0.5 belonged to N. The separate
review queue contained five S at both tolerances. Accepting all five
would leave 35 errors. No human review occurred. Posterior means for
these five were only 0.107–0.240. Tightening the additional gates
retained two proposals. Loosening them admitted two N alongside the
five S. Repeated historical inspection and this sensitivity preclude
using this queue for automatic correction.

**External failure analysis.** Of 9,712 candidates, a posterior mean
above 0.5 selected 129, including 96 S in ten records, 14 N, five V,
one F, five Q and eight unmatched detections. Five V would have been
lost in the V-enriched controls. Requiring a lower fifth percentile
above 0.5 left one S, which failed the final score cutoff. The same
pattern held under the second annotation. These [stage counts](results/hba-coverage.json)
describe the fixed rule after evaluation. No thresholds were re-fitted.

## Individual calibration

These are equally weighted means across patients with candidates.
Each cell gives Brier score / ten-bin expected calibration error (ECE)
on identical residual candidates at 100 ms. Smaller values are better.

| Probability | 852 | Previously held (176) | External (36) |
|---|---:|---:|---:|
| Previous | .39339 / .44107 | .04007 / .06864 | .09598 / .12275 |
| Flat control | .40283 / .42694 | .04136 / .06837 | .09078 / .11660 |
| Hierarchical | .39804 / .44700 | .04013 / .06594 | .09660 / .12585 |
| Uncertainty-weighted | .39521 / .44356 | .04013 / .06786 | .09593 / .12385 |
| Equal blend | .39564 / .44404 | .04001 / .06705 | .09614 / .12532 |
| Local sensitivity | .37957 / .43313 | .04032 / .06794 | .09555 / .12739 |

The hierarchical estimate improved ECE for 130/176 previously held
patients and 17/36 external records. With 10,000 paired patient
bootstrap samples, seed 37, the 95% intervals for mean ECE change
were [−.00574, .00019] and [−.00198, .00866], respectively. External
ECE fell from .03514 to .02909 in V-enriched controls but rose from
.15645 to .16306 in S-enriched records. The flat control had the best
overall external mean Brier and ECE. The equal blend improved both
historical averages slightly. The local score adds a small temporal
vote to the equal blend and improved both measures in 852 only among
these three columns. Both alternatives are diagnostic. Only the
uncertainty-weighted blend enters the locked decision. Results from
one patient or sparse bins carry substantial uncertainty.

The next experiment should assess a separate review budget for cases
with high posterior means and wide intervals. Compare the flat and
hierarchical probabilities on new, independently adjudicated S and V
records, keeping this external sample for regression tests.

## Protocol

This research comparison starts with [the previous temporal decisions](temporal_contrastive_risk.md).
Only a retained V prediction can change to S. Peak positions, excluded
detections and other predictions stay fixed. Matching uses the existing
one-to-one procedure at 100 and 150 ms, including missed references and
extra detections within annotation coverage. A change outside coverage
counts as an error. S→V denotes a reference S classified as V.

Commit `2e11539` fixed a [screening list](../../configs/hba-mgh.json) from
all 250 published .ari files in [MGH/MF v1.0.0](https://physionet.org/content/mghdb/1.0.0/).
We selected 30 records with the most explicit S labels and the ten
remaining records with the most V labels, breaking ties by ID. The
evaluation uses the usual project mapping including A, a, J and S.
Reference enrichment limits prevalence estimates. PhysioNet cautions
that annotations may contain errors. There was no additional adjudication.

Two headers (mgh204 and mgh237) contained just one ECG lead.
For the remaining 38, use lead II when available and the first other ECG
channel, with standard interpolation of sparse invalid samples. SHA-256
identified identical waveforms under mgh040 and mgh229 with different
annotations. Use the lower ID once and repeat with the other annotation.
The 37 distinct waveforms serve as patient proxies. We cannot independently
establish individual identity across these de-identified sources.
All MGH/MF records were external to training, calibration and risk estimation.

## Model and decisions

Commit `a266c4e` fixed the core fit. Of 42 calibration groups, 40
contributed 6,999 candidates including 387 S. Ten regularized coefficients
update the prior log odds from morphology, temporal support and rhythm.
Source and patient intercepts have zero-mean Gaussian priors with fixed
standard deviations 0.50 and 0.85. The power likelihood caps each
patient's contribution at 64 equivalent beats. A Laplace approximation
at the posterior mode gives the joint coefficient covariance. Seventeen
Gauss-Hermite nodes integrate the predictive probability for a new patient.
Prediction marginalizes the patient effect and includes extra variance
for an unseen source. No personal reference labels enter inference.
The posterior spread describes uncertainty in the probability under this
model. It does not bound the observed error rate.

The locked rule downweights the probability update as spread increases.
Its score combines a lower 5th percentile, the blended estimate, patient
support and penalties for uncertainty and disagreement. The lower
percentile must exceed 0.5 and the score must exceed 0.759536 (rounded).
This uses rank 41 of 41 patient maxima on non-S candidates at nominal
alpha 0.025, with an additional floor from the 95 earlier fit groups
and calibration groups. The risk threshold relies on exchangeability.
There is no coverage guarantee under distribution shift.

Commit `56203a7` fixed the remaining hypotheses after historical
inspection and before external scoring. The full automatic rule adds
a route requiring bilateral temporal support, a strong previous score
and a narrow posterior. For SVDB, a separate review queue uses rhythm,
agreement and a beta lower quantile on **predicted** neighbouring S
versus V counts. This quantity measures local voting support. It is
not the posterior probability of a correct diagnosis. Review leaves
the previous label unchanged. The reviewed comparison accepts every
proposal hypothetically. Sensitivity checks vary the additional gates
by 0.025 in both directions. The no-abstention comparison calls S
whenever the Bayesian probability exceeds 0.5.

## Reproduction

Start from the [temporal replay](temporal_contrastive_risk.md) caches
and use a scratch checkout. Keep signals, local caches and audit CSVs
out of version control. The download checks each selected file against
the frozen manifest. Run inference offline on complete recordings.

```sh
uv run --locked python -m scripts.hba_mgh
uv run --locked python -m scripts.hba_cache
uv run --locked python -m scripts.hba_train
uv run --locked --group deep python -m scripts.hba_external
uv run --locked python -m scripts.hba_report
uv run --locked python -m scripts.hba_coverage
uv run --locked python -m pytest -q tests/test_hba.py
uv run --locked --group deep python -m scripts.hba_review signal.csv --leads A B --fs 128 --patient svdb-852 --output audit.csv
```

Supply the recording's frequency, two lead columns and canonical group ID.
The audit rejects fit, calibration and risk IDs. In 852 the direct replay
matched 2,670 positions and previous labels, with probabilities, proposals
and routes verified for all 84 candidates. Review proposals appear in a
separate column from the research decision.

See the [fit and roles](results/hba-frozen.json), [paired counts](results/hba-records.json)
and [group and individual results](results/hba-summary.json).

Data credit goes to Welch JP, Ford PJ, Teplick RS and Rubsamen RM,
J Clinical Monitoring 7(1), 96–97 (1991), [MGH/MF Waveform Database](https://physionet.org/content/mghdb/1.0.0/),
and Pollard et al., [PhysioNet as a global platform for biomedical research](https://doi.org/10.1038/s44360-026-00096-z),
Nature Health (2026).
