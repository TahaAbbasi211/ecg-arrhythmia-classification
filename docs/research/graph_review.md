# Patient-specific graph review of missed F beats

The frozen graph policy found 35 additional reference F beats in 399
requests, saving 163 requests (29.0%) compared with the earlier extended
queue. The recoveries came from 11 patients or records compared with 14.
An exploratory five-hit cap restored the earlier breadth in 421 requests
and lost two recoveries on Long-Term ECG. Both policies remain opt-in.
Every candidate needs its own verified F answer to change a decision.

## Workload and concentration

Each cell gives **additional true F / requests** under perfect answers.
We reuse the [previous study](change_review.md) cohorts, labels, eligibility
and automatic comparator. These records were separate from training and
have already informed earlier research. No fresh cohort was added here.
SLPDB is a single F-positive record selected by annotation. NSRDB ends at
the last annotation. AF records are negative controls. We cannot link
patient identities across databases. Pooled counts describe this workload
and should not be used to estimate prevalence or clinician time.

| Cohort | Records | Previous extended | Frozen graph | Exploratory coverage | Without propagation | Raw edges | Without risk filter |
|---|---:|---:|---:|---:|---:|---:|---:|
| SVDB | 78 | 9/339 | 10/239 | 9/253 | 5/234 | 10/239 | 9/239 |
| MIT-BIH strict DS2 | 21 | 10/89 | 11/71 | 10/75 | 5/63 | 10/70 | 9/69 |
| Long-Term ECG | 7 | 11/39 | 11/31 | 9/29 | 3/21 | 11/31 | 11/31 |
| NSRDB trimmed | 2 | 3/10 | 3/7 | 3/9 | 2/6 | 3/7 | 3/7 |
| Long Term AF | 16 | 0/80 | 0/48 | 0/50 | 0/48 | 0/48 | 0/48 |
| SLPDB | 1 | 2/5 | 0/3 | 2/5 | 0/3 | 0/3 | 0/3 |
| Total | 125 | 35/562 | 35/399 | 33/421 | 15/375 | 34/398 | 32/397 |

The primary graph reached 18 F beats beyond the original shortlist.
One propagation step gave the same aggregate results as five. The raw
edge control retains the same union of candidate nodes, so it only tests
the effect of changing edge weights and neighbours. Adapted edges gained
one MIT-BIH hit. Removing the Bayesian filter changed the order of later
requests and cost two fewer reviews overall. Its observed benefit here
was higher yield. These comparisons have unequal budgets.

| Policy | Reviews | F recovered | Records with recoveries | Largest record | Remaining after dropping each cohort's largest |
|---|---:|---:|---:|---:|---:|
| Previous extended | 562 | 35 | 14 | 7 | 15 |
| Graph | 399 | 35 | 11 | 7 | 12 |
| Compact | 271 | 27 | 8 | 8 | 7 |
| Broad | 641 | 38 | 13 | 7 | 14 |
| Balanced, exploratory | 419 | 30 | 13 | 5 | 11 |
| Coverage, exploratory | 421 | 33 | 14 | 5 | 14 |

Coverage saved 141 requests (25.1%) compared with extended. The largest
record accounted for 5/33 (15.2%) compared with 7/35 (20.0%). This reduction
partly follows from the cap itself. Dropping each cohort's largest still
left one fewer hit. Fewer requests and more even counts do not establish
generalization to new patients.

On SVDB, graph recovered seven of its ten hits on 873. Across the rest
it found three, losing the hit on 875. Simulated F precision was 10/25
(40.0%) and recall was 10/23 (43.5%). Coverage and extended each found
five on 873 and four elsewhere across the same five patients in total.
Their simulated precision was 9/24 (37.5%) and recall was 9/23 (39.1%).
Coverage saved 86 requests (25.4%). The actual beats differed even when
counts matched. No policy improved the automatic classifier. Protection
of N, S and V and zero additional false F rely on correct verification.
Review errors and clinical time were not measured.

## Selection and risk model

[Commit e27ea26](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/commit/e27ea26)
fixed the graph policy and controls before graph replay. We used the
previous out-of-fold teacher and student scores for 54 development
patients from MIT-BIH DS1 and INCART. We estimated yield by teacher rank
(top two, next three, remaining seeds, added neighbours). Each patient
contributes one F fraction per populated tier after excluding Q. Smoothing
adds 0.25 hits and one total observation. Each of four folds uses priors
from the other three. All development patients supply the replay priors.

The final [development grid](results/gr-frozen.json) compared 144 choices
after an initial development screen. Among rules averaging at most 3.5
requests per development patient we prioritized patients helped, then
hits outside the largest contributor, total hits and fewer requests.
The selected rule found 29 F across ten patients in 174 requests, with
21 outside the largest. These are selection scores.

1. For one complete recording, start from the change-point shortlist.
   Exclude prior S and F decisions. Adapt the 32-value QRS embedding
   using the patient's unlabelled beats. Median-center, rotate into the
   eigenbasis of the second moment and scale each axis by the square
   root of ridge divided by eigenvalue plus ridge. Ridge is the larger
   of 0.002 and the mean eigenvalue. Concatenate 0.8 times the original
   vector and 0.6 times the adapted one. This offline step uses future
   waveform context and leaves neural weights fixed.
2. Take the union of each seed's nine closest eligible beats including
   itself in both spaces. On that union use six directed neighbours per
   node where available. Weight by exp(−squared distance / 0.006) and
   divide by the larger of one and the row sum. Propagate separate F
   and negative signals for five steps with damping 0.92, clamping
   verified answers. Q consumes a request without adding evidence.
3. For tier rate p and propagated positive and negative evidence u and v,
   use Beta(4p + 6u, 4(1 − p) + 6v + 0.25n), where n counts non-F,
   non-Q answers. Filter a node when the posterior probability of yield
   below 2% exceeds 0.55. The fractional counts are a heuristic for
   review value. Correlated graph evidence precludes interpreting this
   as a calibrated bound on clinical errors.
4. Rank by teacher and earlier evidence, change, disagreement, previous
   referrals, posterior mean and graph signals. Give the strongest N
   and V seeds above the teacher floor a 0.25 bonus. After three requests
   require u above 0.025 and greater than v. Stop on exhaustion or eight
   requests. Compact starts follow-up after two, broad after five with
   a 0.65 risk threshold.

After observing concentration, we tried balanced and coverage. Both allow
up to two extra contested N/V checks following an N/V conflict in the first
three answers and relax the follow-up threshold to 0.65. Balanced stops
at six requests. Coverage allows eight, exempts earlier referrals from
the risk filter and stops after five F confirmations. Both need independent
confirmation before adoption.

## Reproduction and offline review

Replay from the [manifest](results/gr-study.json) and sparse archives.
These contain derived graph data and separate reference answers. A
generator receives only the answer at its requested node. The report
checks hashes, shortlist alignment and baseline metrics against the
[previous results](results/dc-summary.json). See [full results](results/gr-summary.json)
for request counts, per-record hits, budgets and paired comparisons.

```sh
uv run --locked python -m scripts.gr_report
uv run --locked python -m pytest -q tests/test_graph_review.py
```

For regeneration, prepare the [parent study](change_review.md#reproduction-and-one-patient-csv)
and its local caches in a separate checkout, then run in order.

```sh
uv run --locked python -m scripts.gr_freeze
uv run --locked --group deep python -m scripts.gr_study
uv run --locked python -m scripts.gr_report --write
```

The previous active mode remains the default. Choose graph, graph-compact,
graph-broad, graph-balanced or graph-coverage. Keep the same recording
in mV, mode, leads and sampling rate throughout. Omit the second column
for single-lead input. Verify recording identity separately.

```sh
uv run --locked --group deep python -m scripts.dc_review input.csv --column a --second-column b --fs 128 --mode graph-coverage --output first.csv
uv run --locked --group deep python -m scripts.dc_review input.csv --column a --second-column b --fs 128 --mode graph-coverage --answers answers.csv --output next.csv
```

Append only the requested peak (request_review equal to 1) and its verified
N, S, V, F, Q or X label to a CSV headed `peak_360hz,label`. Submit the
complete ordered history, using a fresh output name each time. Stop when
no request remains. Only verified F changes the previous decision.
