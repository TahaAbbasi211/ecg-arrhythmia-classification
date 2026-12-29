# Selective experts for residual S beats called V

**Research only.** An exploratory recurrent rhythm rule made four
correct changes in 852. Automatic coverage did not extend to the new
waveforms. The production classifier and exported assets are unchanged.

## Automatic decisions

| Group | Groups with S→V / total | S→V before | S→V after | Groups helped | Incorrect changes |
|---|---:|---:|---:|---:|---:|
| SVDB 852 | 1/1 | 40 | 36 | 1 | 0 |
| Previously held | 50/222 | 450 | 442 | 2 | 0 |
| MGH/MF used for adaptation | 25/37 | 695 | 678 | 4 | 0 |
| Fresh MGH/MF | 16/38 | 454 | 454 | 0 | 0 |
| Fresh excluding mgh020 | 15/37 | 430 | 430 | 0 | 0 |

These are paired counts at 100 ms. Automatic changes were identical at
150 ms, where fresh S→V stayed at 457. No evaluated window or group
lost N or F performance or V recall under the full policy. The last
row is a subset. The first three rows informed development, so only
the fresh sample evaluates generalization. Its complete abstention
provides no evidence that active automatic changes would be safe there.

**852.** The four changes came from the previous five review proposals.
No reference labels enter inference. S recall rose from 69.78% to
71.03%. The population mixture itself assigned S probabilities of just
0.038–0.052 to these four and consensus alone recovered none. The
recurrence rule was designed after examining historical errors. Its
effect is sensitive to thresholds. Tightening the additional gates
retained only one correction. Loosening them recovered five here and
introduced two incorrect N changes elsewhere in the held set. The
remaining review queue in 852 included one S and four N.

**Other groups.** Seven of eight previously held recoveries came from
s3077 and one from s3073. None came from other held SVDB patients.
The initial threshold changed two N incorrectly in the adaptation data.
On the new records 428 of 454 errors reached the 4,926 candidates.
The simple 0.5 cutoff would recover 149 S while making 169 incorrect
changes including 15 true V. The looser variant recovered one fresh S
but failed the historical no-regression check. No policy was changed
in response to the fresh results.

## Review at equal cost

| Group | Slots per method | S found by priority / ranking | Groups reached with S by priority / ranking |
|---|---:|---:|---:|
| 852 | 5 | 1 / 0 | 1 / 0 |
| Previously held | 508 | 105 / 101 | 33 / 34 |
| Fresh | 98 | 39 / 39 | 12 / 11 |
| Fresh excluding mgh020 | 93 | 35 / 34 | 11 / 10 |

At 100 ms the fresh priority queue spanned 26 records. It included
39 S, 33 N, 14 V and 12 unmatched detections. Coverage of the 16
records with S→V rose from 68.75% to 75% at identical review volume.
At 150 ms both methods found 40 S across 13 versus 12 records.
Queue matches are neither automatic changes nor reviewer decisions.
The paired archive's review and ranking metrics simulate accepting
every proposed change for diagnostic purposes only.

## Probability quality

Each cell gives mean patient Brier score / mean ten-bin patient ECE
on the same residual grid at 100 ms. The previous score is the
uncertainty-weighted hierarchical blend. The pooled control uses
global calibration for the same three specialists.

| Group with candidates | Previous | Pooled | Domain-adaptive mixture |
|---|---:|---:|---:|
| 852 | .39521 / .44356 | .45154 / .48045 | .46199 / .49052 |
| Previously held (176) | .04015 / .06785 | .03399 / .07477 | .03426 / .06601 |
| Fresh (37) | .08696 / .10809 | .07711 / .10399 | .07324 / .11311 |
| Fresh V controls (10) | .00124 / .01652 | .00303 / .03507 | .00790 / .06081 |

The fresh paired 95% patient bootstrap intervals for change from the
previous score were [−.03164, .00202] for Brier and [−.02325, .03008]
for ECE (10,000 draws, seed 37). Calibration gains were inconsistent.
The fusion specialist alone had lower fresh ECE (.09663) than the
mixture. The fresh V controls had no S→V errors and both reliability
metrics worsened there. Fresh S recall was 16.21% overall and 47.31%
without mgh020. The next priority is to test separate calibration for
V-heavy recordings and require independent replication of the SVDB
recurrence rule before considering deployment.

## Scope and separation

Start with the [hierarchical audit](hierarchical_abstention.md) automatic
decisions. Only a remaining V prediction on the retained grid can become
S. Recompute the previous confusion matrices and verify candidate counts
and labels before applying the new layer. Evaluate all predictions at
100 and 150 ms using the same peak matching and annotation coverage.
Unmatched or out-of-coverage changes count against the proposed rule.
All inference uses complete recordings, including future context.

Commit `4bade2f` fixed a [second sample](../../configs/sme-mgh.json) from
[MGH/MF v1.0.0](https://physionet.org/content/mghdb/1.0.0/).
The original sample and a pilot record (mgh001) were excluded by waveform
SHA-256. Among the remaining 209 records, rank by mapped S counts
(A, a, J and S) and take 30 unique waveforms. Take ten other waveforms
by mapped V counts (V and E), breaking ties by ID. This is a deliberately
enriched sample. The 37 distinct waveforms tested in the previous study
now contribute to development, with a repeating fit, calibration, fit,
risk assignment by ID within each original sampling stratum.

The new sample has 38 eligible waveforms. Two records (mgh074 and
mgh246) lack a second ECG lead. Lead II is preferred, followed by
the first other ECG lead. The mgh127 header gives a zero length.
A temporary header derives 1,240,487 frames from 14,885,844 bytes of
eight-channel packed 12-bit data. Both selected channels must match
the original digital checksums. No raw files were modified. The
sensitivity analysis excludes mgh020 with its 6,475 J annotations.
Record IDs proxy patients. Waveform disjointness and patient group
separation do not establish identity across de-identified sources.
The published annotations may contain errors and have no further
adjudication here.

## Model

Commit `c20321e` fixes the [specialists and calibration](results/sme-frozen.json).
Each specialist uses 60 depth-three gradient-boosted trees. The first
uses two-lead waveform features, the second uses rhythm and neighbourhood
support, and the third uses all inputs including earlier probabilities.
The fit caps the initial contribution of each patient at 128 equivalent
beats and doubles S weights. The 107 contributing fit groups supplied
24,047 examples, including 1,137 S. The exported tree traversal is
checked against the trained estimators. Inference uses the saved arrays.

On 49 other contributing groups, fit positive logit slopes and offsets
globally and within each source. Penalize departures from the global
parameters. Shrink source losses toward pooled losses with a weight
equivalent to 128 observations. A softmax over negative calibrated
log loss and disagreement with the median assigns per-beat mixture
weights. An unseen source falls back to the global calibration.
The initial score subtracts weighted expert standard deviation from
the mixture. The threshold is the maximum non-S score across the risk
groups, floored at 0.70. This is an empirical filter. Its calibration
does not extend to an arbitrary new source.

Commit `7f24a86` fixes the following hypotheses after historical
inspection and before scoring the second sample.

* Consensus requires patient and bilateral timing support. A second
  route combines a high mixture score, the preceding flat calibration
  and corroboration from an earlier probability or joint morphology.
* A separate SVDB recurrence rule considers only earlier signal-derived
  review flags. It requires at least 60 similar S predictions, sustained
  timing support, a smaller distance to S than N in both QRS and joint
  views, and limited expert spread. This explicit override can contradict
  the population probabilities. Low spread can also mean agreement on
  a low probability. The targeted 852 analysis is retrospective.
* The review queue gives priority to previous review flags and otherwise
  combines the mixture, flat and local estimates and patient support.
  It penalizes disagreement and V-like neighbours. At most five candidates
  per recording interval are queued, with no automatic change. The
  comparator ranks by the mixture alone at the exact same interval cost.
  Review yield counts matches with published S labels. No reviewer took
  part. Other comparisons perturb the additional thresholds by 0.025
  or use a simple mixture cutoff of 0.5.

## Reproduction

Rebuild the previous study first. Use a scratch checkout, keep raw ECG,
caches and audit CSV files local and use the locked environments.

```sh
uv run --locked python -m scripts.sme_mgh
uv run --locked python -m scripts.sme_cache
uv run --locked python -m scripts.sme_data
uv run --locked python -m scripts.sme_train
uv run --locked --group deep python -m scripts.sme_external
uv run --locked python -m scripts.sme_report
uv run --locked python -m pytest -q tests/test_sme.py
uv run --locked --group deep python -m scripts.sme_review signal.csv --leads A B --fs 128 --patient svdb-852 --output audit.csv
```

Supply the actual two ECG columns, sampling rate and canonical group ID.
The CSV separates proposals from research decisions. The direct 852
replay matched all 2,670 positions and previous labels and all 84
candidate rows including probabilities and routes.

See the [channel screen](../../configs/sme-channels.json), [paired counts](results/sme-records.json)
and [group and individual metrics](results/sme-summary.json).

Data credit goes to Welch JP, Ford PJ, Teplick RS and Rubsamen RM,
J Clinical Monitoring 7(1), 96–97 (1991), [MGH/MF Waveform Database](https://physionet.org/content/mghdb/1.0.0/),
and Pollard et al., [PhysioNet as a global platform for biomedical research](https://doi.org/10.1038/s44360-026-00096-z),
Nature Health (2026).
