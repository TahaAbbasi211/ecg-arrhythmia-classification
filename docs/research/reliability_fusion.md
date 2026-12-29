# Reliability-weighted fusion for residual S beats called V

The offline research policy automatically corrected the three previously
reviewed beats in SVDB 852. Two additional historical held patients
and two patients in a previous MGH/MF sample benefited. The frozen
policy made no changes in the newly selected SDDB intervals or the
four single-channel MGH/MF recordings. Production stays unchanged.

## SVDB 852

The comparator is the [previous automatic rule](label_shift_bayes.md)
before reference-assisted review. This run starts at 36 errors. No
reviewed change is counted twice. Scores are model outputs and have
no established calibration for this rare route.

| Peak at 360 Hz | Previous S | Fused S | Donor margin | Estimated saving | Required saving | Action |
|---:|---:|---:|---:|---:|---:|---|
| 52,562 | .436 | .903 | −.134 | .797 | .573 | V to S |
| 130,276 | .401 | .910 | −.302 | .753 | .605 | V to S |
| 225,967 | .398 | .901 | −.302 | .705 | .575 | V to S |

All three match the [previous native annotation audit](results/lsb-852.json).
The automatic total fell to **33**, with S recall rising from 71.03% to
71.96% and S precision from 83.52% to 83.70%. All three negative margins
show that another class had closer prototypes. The changes rely on
repeated timing evidence and an earlier automatic S anchor. Removing
this route left 36 errors. No fit, calibration or risk patient met its
entry conditions. This is an extrapolation on a repeatedly examined
target with known outcomes. Independent replication remains necessary.

## What was frozen

1. Commit `ca84c5e` reserved a [ten-minute window](../../configs/rbf.json)
   from each of 12 annotated SDDB records. Each interval maximizes
   the number of published S-group beats among complete windows
   outside the earlier F experiments. Ties use the first interval.
   The patients appeared in earlier work. Four previously excluded
   MGH/MF recordings have one usable channel. For this sensitivity
   test both model inputs receive the same signal. They supply one
   physical measurement. Record identifiers are proxies for identity.
2. Commit `7939925` froze the [model and roles](results/rbf-frozen.json)
   before scoring those windows. The pipeline uses canonical SDDB
   identifiers to prevent numeric IDs from being interpreted as AF
   patients. The earlier fit, calibration and risk splits contain
   114, 52 and 49 groups. The 222 historical held groups and earlier
   MGH/MF samples had already been inspected during development.
3. The prototype bank uses fit annotations only. Its 21 inputs
   describe RR intervals, amplitude, sharpness and waveform similarity
   to the preceding beat. It excludes neighbour labels and classifier
   outputs. Median scaling and up to three coordinate-wise median
   centres per patient and class yield 82 N, 48 S and 94 V donors.
   Each query excludes its patient's centres. Class distance is the
   median of the three closest distinct donors' minimum L1 distances.
4. The two starting distributions are the original class model and
   the shifted prior before RR updating. Inverse mean patient Brier
   weights on calibration give the original model 50.36% weight.
   In eligible beats the S/V log odds receive an RR term and a bounded
   donor term. The smoothed log S/V vote ratio is multiplied by
   temporal support, the fraction n/(n+24) and the square root of
   min(n,100). The vote count n excludes the current beat. Correlated
   predictions are pseudo-evidence. This is a discounted Bayesian
   odds approximation. The other four probability masses stay fixed
   at their pooled values.
5. The ordinary route requires a short interval, high prior S support,
   more than three S votes per V vote, and an S donor distance at
   least 5% smaller than the nearest alternative. The anchor route
   retains the earlier repeat criteria, including at least 60 S votes.
   It checks S plausibility against the 90th percentile of calibration
   S distances and the 97.5th percentile of relative distances.
   This permits a closer alternative. Both routes require positive
   savings above a floor of .40 plus penalties for unreliable votes,
   negative donor margins and shifts in the S prior. The risk split
   contained only one eligible case, rejected by the prototype check.
   Empirical negative maxima left the preset floors unchanged.

Inference accepts signal-derived features and a canonical identifier.
Neither the 852 annotation symbols nor the audited peak indices enter
the decision. Windows use both earlier and later beats. The research
implementation has no causal streaming guarantee.

## Paired validation

The [paired archive](results/rbf-records.json) and
[primary summary](results/rbf-summary.json) preserve changes and
ablations at 100 and 150 ms. The [follow-up](results/rbf-followup.json)
is a separate exploratory analysis. Each column gives residual S
called V relative to the same previous automatic comparator.

| Cohort | Groups | Previous | Frozen fusion | With follow-up |
|---|---:|---:|---:|---:|
| SVDB 852, separate | 1 | 36 | 33 | 33 |
| Historical held | 222 | 430 | 428 | 427 |
| Prior MGH/MF sample 2 | 38 | 447 | 444 | 443 |
| Prior MGH/MF samples 3–5 including supplement | 103 | 89 | 89 | 89 |
| Two-lead ST Change | 18 | 32 | 32 | 32 |
| New SDDB intervals | 12 | 9 | 9 | 9 |
| Single-lead MGH/MF | 4 | 283 | 283 | 281 |
| Single-lead ST Change controls | 10 | 1 | 1 | 1 |

The historical gains came from svdb-892 and af-100. Earlier automatic
corrections were confined to ltstdb-s3073 and ltstdb-s3077 in the
preceding experiment. Across these two successive layers the number
of historical held patients helped increased from two to four.
MGH/MF sample 2 gained two beats in mgh020 and one in mgh120.
The static and tighter thresholds gave the same primary counts on
these cohorts. Removing donor checks and donor evidence caused a V
loss on the broad historical grid and one unmatched change on MGH/MF
sample 2.

The full and follow-up policies made zero observed wrong changes at
both tolerances, preserving N and F metrics and V recall. The held V
recall remained 92.02%. These observations do not establish clinical
non-inferiority. There were only eight eligible S errors in SDDB and
267 on the single-lead MGH/MF grid. Of the latter, 266 came from
mgh237. Zero changes give no estimate of correction precision.

### Single-channel follow-up

After inspecting mgh237, commit `1e1408e` preserved the initial results
and froze an additional route before testing ten remaining ST Change
recordings. It requires high S scores from three earlier models, at
least ten similar S predictions, a limited pause, separation from N,
a distance to S within 5% of the V distance and a cost saving over
.75 plus a disagreement penalty. Its two correct mgh237 changes are
retrospective. The additional historical and MGH/MF sample 2 gains
came from s3077 and mgh176. The ten single-lead controls supplied only
one S-to-V error and no changes. The next validation needs previously
unexamined people with frequent S-to-V errors, including independent
examples of the anchor route.

## Reproduction

Start from the [previous caches](label_shift_bayes.md). The external
preparation steps fetch public signals locally and check pinned hashes.
The CSV defaults to the frozen rule. The optional follow-up flag
selects the second analysis.

```sh
uv run --locked --group deep python -m scripts.rbf_external
uv run --locked python -m scripts.rbf_train
uv run --locked python -m scripts.rbf_report
uv run --locked --group deep python -m scripts.rbf_single
uv run --locked python -m scripts.rbf_followup
uv run --locked python -m pytest -q tests/test_rbf.py
uv run --locked --group deep python -m scripts.rbf_review signal.csv --leads A B --fs 128 --patient svdb-852 --output audit.csv
uv run --locked --group deep python -m scripts.rbf_review single.csv --single-lead A --fs 360 --patient mghdb-mgh237 --followup --output sensitivity.csv
```

Data attribution and usage terms are available from PhysioNet for
[SVDB](https://physionet.org/content/svdb/1.0.0/),
[SDDB](https://physionet.org/content/sddb/1.0.0/),
[MGH/MF](https://physionet.org/content/mghdb/1.0.0/) and
[ST Change](https://physionet.org/content/stdb/1.0.0/).
