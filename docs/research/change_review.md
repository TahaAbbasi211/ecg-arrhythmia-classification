# Sequential review of low-scoring F candidates

On SVDB, the primary rule surfaced five of 23 reference F beats in 282
requests. The prespecified sensitive rule surfaced six in 336 requests
across five patients. Only one newly evaluated patient had reviewed F
annotations. The results are insufficient to establish generalization.
No automatic classification changed. Every correction below assumes the
reviewer supplies the correct reference label at the requested peak.

## Evidence and workload

Each entry gives additional true F found / proposed reviews. A review of
a non-F or an excluded Q consumes a request. Count a detected F that was
already correct only in the baseline. Keep extra detections, unresolved
referrals and missed reference beats in the same accounting as the parent.

| Source | Patients or records | Automatic true F / reference F | Static order | Active | Sensitive | Exploratory extended |
|---|---:|---:|---:|---:|---:|---:|
| SVDB | 78 | 0/23 | 4/282 | 5/282 | 6/336 | 9/339 |
| New SLPDB record | 1 | 1/4 | 0/5 | 1/5 | 2/5 | 2/5 |
| MIT-BIH strict DS2 | 21 | 108/387 | 10/77 | 9/77 | 9/88 | 10/89 |
| Long-Term ECG | 7 | 501/2,908 | 6/35 | 8/35 | 8/35 | 11/39 |
| NSRDB through last annotation | 2 | 0/8 | 2/10 | 3/10 | 3/10 | 3/10 |
| Long Term AF | 16 | 0/0 | 0/77 | 0/77 | 0/80 | 0/80 |

The static control uses the same initial scores and no updates. Adaptive
ranking improved SVDB by one hit at equal cost but lost one on MIT-BIH.
All 80 sensitive requests on the AF controls were unproductive. The study
measures potential review yield, with no measured clinician time or error
rate. F precision and the N, S and V metrics are preserved under perfect
verification because only reference F can be changed. Do not infer the
same result under reviewer mistakes. The automatic comparator and deployed
model are unchanged.

### SVDB

* Sensitive recovered two former N, two V and two deferred beats.
  Four of six had teacher scores below 0.50, a descriptive cutoff on
  uncalibrated scores. The simulated F precision was 6/21 (28.57%) with
  recall 6/23 (26.09%). The queue yield was 6/336 (1.79%).
* Active recovered five F, including three with teacher scores below
  0.50. Removing change weighting from the final ranking gave four hits
  in 264 requests. Removing disagreement weighting gave five in 278.
  Both controls retain the original shortlist. A fixed teacher top-five
  found three in 390. No single component consistently won across sources.
* The [earlier single-scale backlog](temporal_fusion.md) found five in
  234 requests. Sensitive gained one but required 102 more requests.
  After inspecting the errors we tried follow-up matching. The lean
  alternative found six in 209, all from only three patients. Extended
  found nine in 339, with simulated precision 9/24 (37.50%) and recall
  9/23 (39.13%). All three extra hits over sensitive came from record 873.
  Four of nine hits remained outside this record.
* The descriptive 95% patient bootstrap intervals for counts recovered
  were 1–11 for active, 1–12 for sensitive and 1–22 for extended. The
  2,000 resamples ignore post hoc selection. These cohorts were examined
  before this study. No patient in this replay supplied training labels.

### New F-positive patient

We inventoried all 18 ECG annotation files of the [MIT-BIH Polysomnographic
Database](https://physionet.org/content/slpdb/1.0.0/) (Moody, 1999,
[DOI](https://doi.org/10.13026/C23K5S), PhysioNet, RRID SCR_007345).
The source describes review and correction of QRS annotations in WAVE.
We used the published uppercase F codes without a new clinical adjudication.
Only slp61 had these codes. The [inventory](../../configs/change-slpdb.json)
pins all annotation hashes and this recording's header and signal. This
selection on F presence cannot estimate prevalence. Patient identities
across independent databases cannot be verified globally.

Use its full 250 Hz ECG channel. The other channels are not ECG leads.
For this source alone, stop at the existing single-lead combined F recovery
decision. The two-lead comparator is unavailable here. Analyze segments
of at most one hour and use one budget for the entire recording.
The comparator found one of four F and called the other three V.
Active recovered one. Sensitive recovered two at queries four and five,
moving simulated recall from 25% to 75% and precision from 25% to 50%.
Neither additional beat had a teacher score below 0.50. We have no fresh
confirmation of the low-score effect. The global threshold and the
control without change weighting also found two. The lean option stopped
before either hit. NSRDB and all other comparison cohorts are reused
[residual study](residual_student.md) data and are reported separately.

## Selection and validation

Commit `ff6fab2` froze the original rankers and [operating points](results/dc-frozen.json)
before external scoring. The development proxy uses the 54 patient groups
and nested out-of-fold predictions from the residual study. It has N, S
and V decisions and does not model the full referral history. We tried
225 parameter combinations, choosing patient coverage first, then hits
outside MIT-BIH 208, total hits and lower cost under an average ceiling of
four requests on development. This ceiling is not a test-time guarantee.
Development active found 19 F in 12 patients with 209 requests, compared
with 17 in 11 patients for static. MIT-BIH 202 stays excluded.

1. Compute normalized QRS shape from the first lead. Compare adjacent
   windows of 1, 4 and 12 beats with a vector CUSUM contrast. Standardize
   against each segment's median and median absolute deviation and map
   the strongest positive deviation z to z/(z+4). Both sides of a detected
   boundary receive evidence. This uses future context and is offline.
2. Combine the temporal teacher and the mean of three student scores
   with weights 0.8 and 0.2. Measure disagreement by their absolute
   difference. For each of N, V, X and deferred outcomes, keep the union
   of six highest teacher and six highest morphology and disagreement
   weighted proposals. Include the first five referrals. Leave S and
   previous F decisions untouched.
3. Multiply the combined score by 1 + 0.7 times the change statistic
   + 0.2 times disagreement. Require the largest of 0.40, 80% of the
   class maximum and a patient background floor (median plus four scaled
   median absolute deviations, capped at 0.65). Give the earliest three
   referrals priority regardless of the floor. Sensitive also retains N
   and V if teacher evidence reaches 0.20 and half the class peak, with
   disagreement at least 0.10.
4. Ask for the highest remaining utility. Update scores for similar QRS
   shapes using squared cosine excess over 0.85 scaled to [0,1]. An F
   answer raises priority by up to threefold, a non-F lowers it by up to
   65%, and Q has no effect on other scores. Ask at most five questions,
   or three for compact. A label never changes another beat automatically.
5. The exploratory follow-up was designed after observing record 873.
   Search for N beats with QRS cosine at least 0.995 to a verified F.
   Stop on the first non-F neighbour. Matched can spend two remaining
   slots after two confirmations. Lean starts with three requests and
   can add two. Extended starts with five and can add three. Each new
   match needs its own answer. The report counts low teacher hits only
   when a teacher score was archived. Three added SVDB matches were
   outside the original candidate log.

## Reproduction and one-patient CSV

Replay the [full results](results/dc-summary.json) without ECG downloads
or PyTorch. The decision logs contain scores, indices, candidate similarities
and reference answers. They do not contain raw recordings.

```sh
uv run --locked python -m scripts.dc_report
uv run --locked python -m pytest -q tests/test_change_review.py
```

For regeneration prepare the [residual study](residual_student.md#reproduction)
in the same CPU environment. Use a separate checkout for new training.
The fetch step requires access to PhysioNet.

```sh
uv run --locked python -m scripts.dc_fetch
uv run --locked python -m scripts.dc_freeze
uv run --locked --group deep python -m scripts.dc_study svdb mitdb ltdb nsrdb_trim ltafdb slpdb
uv run --locked --group deep python -m scripts.dc_near
uv run --locked python -m scripts.dc_report --write
```

Use one complete recording in mV. Omit the second column for single-lead
review. Keep the input, sampling frequency, columns and mode unchanged.
Use a fresh output filename on each pass.

```sh
uv run --locked --group deep python -m scripts.dc_review input.csv --column a --second-column b --fs 128 --mode sensitive --output first.csv
uv run --locked --group deep python -m scripts.dc_review input.csv --column a --second-column b --fs 128 --mode sensitive --answers answers.csv --output next.csv
```

For the row with `request_review` equal to 1, append its `peak_360hz`
and verified label to a separate CSV headed `peak_360hz,label`. Use N,
S, V, F, Q or X. Supply the entire history in request order each time.
Stop when there is no request. The script rejects reordered and duplicate
answers. Verify the input identity separately. Only an explicit F changes
the previous decision. No answers are uploaded.
