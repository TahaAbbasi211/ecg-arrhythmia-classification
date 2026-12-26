# Selective review of fusion alarms on new patients

**Research decision.** Keep the deployed model unchanged. The primary rule
deferred 82 of 103 false F calls on the new F-positive cohort. It also deferred
19 of 42 true calls. Automated F1 fell from 0.275 to 0.225. Mean patient loss
exceeded the 10% target and joint prediction-set coverage was only 3/9.
The procedure cannot establish reliable control for a new clinical population.

## External evaluation

[Klehs, Franke, Alhamad, Gebauer, L. Teich, T. Teich and Paech (2025)](https://doi.org/10.13026/7a4j-vn37)
provided the [Leipzig Heart Center ECG Database v1.0.0](https://physionet.org/content/leipzig-heart-center-ecg/1.0.0/)
on PhysioNet, RRID SCR_007345, under the Open Data Commons Attribution License
v1.0. The authors describe manual annotations by one ECG expert, checked and
corrected by a second, with additional consultation for ambiguous segments.
These are electrophysiology studies of children and patients with congenital
heart disease. Stimulation, pacing and rhythms differ from ambulatory ECGs.

We inventoried all 39 distinct patients before scoring. The ten patients with
uppercase F had 160 annotated fusion beats. We used their complete recordings.
For the 29 patients without F we used up to the first 180 seconds each.
We report the groups separately because sampling depended on F presence and
duration. These data were new to this project. There is no shared identifier to
cross-check identities across databases. No Leipzig labels entered fitting,
threshold calibration or test-time support. The [frozen calibration](results/cp-frozen.json)
was committed at `fd73fb9` before scoring.

Decode leads II and V1 at 977 Hz, resample to 360 Hz and match detections to
references one-to-one within 36 samples. Include misses, extras and previous
abstentions. Use the project's NSVFQ mapping. The [annotation conventions](https://physionet.org/static/lightwave/doc/annotations.html)
distinguish F from lowercase f (paced fusion). Paced beats, f, Q and local X
and b codes participate in alignment but are excluded from class metrics.
A call on an excluded reference still contributes to workload. Count neither
a referral nor a missed beat as a correct automatic detection.

## Patient-level calibration

Use the full timeline and no support labels. The base is the confirmed
two-lead research comparator with its existing low-rate fallback. The prior
[temporal study](temporal_review.md) used a labeled prefix and a scored suffix,
so its counts have different denominators. Here only the F calls can change.
The frozen temporal model uses historical prototypes. Score each valid call
by the geometric mean of its calibrated temporal F output and the lower of
the two frozen F ranker scores. This score is used for ordering. Missing
dual-lead support forces review.

The European ST-T archive has 79 patient groups. Of these, 49 had at least
one valid F proposal with an evaluable reference or unmatched detection.
Use these patients for calibration only. This archive was examined previously
in the research program. We did not refit the underlying classifiers.

* Following [split conformal prediction](https://arxiv.org/abs/2107.07511),
  assign nonconformity 1 − score for F and score for other. Take each patient's
  maximum over evaluable proposals. At alpha 0.10 the 45th smallest maximum
  gives q = 0.673086. Include a label if its nonconformity is at most q.
  Joint coverage requires every eligible proposal for one patient to contain
  the correct binary label. It says nothing about missed F beats.
* For [conformal risk control](https://arxiv.org/abs/2208.02814), divide retained
  false F calls by the number of originally scorable, evaluable F proposals
  in that patient. Patients have equal weight. This differs from one minus
  precision, whose denominator shrinks with deferrals. Choose the smallest
  cutoff t with (1 + sum of patient losses) / (n + 1) at most 0.10 using
  the strict rule score > t. At t = 0.517749 the corrected estimate is 0.09887.
  If calibration is too small for the budget, refer every call.
* Keep F only for a singleton F set above t. Otherwise return REVIEW, including
  empty, ambiguous and other-only sets. This extra filter cannot increase
  the bounded loss. At the primary operating point q is stricter than t.
  The combined and set-only rules made identical decisions. Neither method
  guarantees a bound for an individual. Patient exchangeability is doubtful
  under the observed cohort shift.

## Outcomes

| Arm | Patients | Reference F | Auto TP before → after | Auto FP before → after | F precision | F recall | New reviews |
|---|---:|---:|---:|---:|---:|---:|---:|
| Leipzig F-positive | 10 | 160 | 42 → 23 | 103 → 21 | 29.0% → 52.3% | 26.3% → 14.4% | 130 |
| Leipzig controls | 29 | 0 | 0 → 0 | 13 → 0 | 0% → undefined | undefined | 28 |
| Historical MIT-BIH strict | 21 | 387 | 161 → 107 | 83 → 15 | 66.0% → 87.7% | 41.6% → 27.6% | 122 |
| Historical SVDB | 78 | 23 | 2 → 0 | 79 → 17 | 2.5% → 0% | 8.7% → 0% | 64 |
| Historical Long-Term ECG | 7 | 2908 | 1156 → 496 | 1837 → 373 | 38.6% → 57.1% | 39.8% → 17.1% | 2124 |

All N, S and V prediction columns and reference totals were preserved
patient by patient. On Leipzig positives 176 initial alarms included 31
excluded references. The 130 referrals included 82 FP, 19 TP and 29 excluded.
Two excluded alarms remained automatic. Controls had 15 excluded referrals
and one excluded automatic alarm. Review outcomes have not been measured.

Of the 23 retained true positives, 21 came from x104 and two from x107.
Excluding the largest contributor to false-alarm reduction leaves 23 of the
82 deferred false positives. A 2,000-resample patient bootstrap gives a wide
95% percentile interval of 14–201 deferred FP per resampled ten patients.
The original classifier missed 118 reference F cases before selection,
including 62 classified V, 35 N, 19 X and two missed detections.
Further work should address the F-to-V errors and validate a revised scorer
on another independently annotated population.

| Arm | Eligible patients | Joint coverage | Mean loss | Worst loss | Patients above 10% |
|---|---:|---:|---:|---:|---:|
| Leipzig F-positive | 9 | 33.3% | 14.3% | 40.9% | 5 |
| Leipzig controls | 4 | 100% | 0% | 0% | 0 |
| MIT-BIH strict | 14 | 71.4% | 3.8% | 42.9% | 1 |
| SVDB | 25 | 68.0% | 18.1% | 100% | 7 |
| Long-Term ECG | 7 | 14.3% | 14.6% | 30.8% | 5 |

### Sensitivity analysis on Leipzig positives

| Selector | Auto TP | Auto FP | Reviews | Mean loss |
|---|---:|---:|---:|---:|
| Risk only at 10% | 25 | 30 | 117 | 24.1% |
| Sets only at 10% | 23 | 21 | 130 | 14.3% |
| Combined at 10% | 23 | 21 | 130 | 14.3% |
| Combined at 5% | 10 | 4 | 162 | 2.7% |
| Combined at 20% | 24 | 28 | 121 | 23.1% |
| Exploratory recording cap | 3 | 3 | 170 | 2.4% |

The 5% and 20% policies were frozen alongside the primary rule. After seeing
the primary results we also tested a recording cap. Keep at most floor(0.10
times the number of valid scored proposals), ordered by descending score with
earlier detections breaking ties. This uses all scored proposals, including
those without an evaluable reference. It bounds output volume. The worst
evaluable loss was still 12.5%. The cap retained only 3/160 reference F beats.

## Reproduction

The [aggregate report](results/cp-summary.json) can be checked from committed
per-patient event matrices and F proposals without raw signals or PyTorch.

```sh
uv run --locked python -m scripts.cp_report
```

For regeneration use the [prior research checkpoints and caches](temporal_review.md#reproduction).
The [cohort manifest](../../configs/conformal-leipzig.json) pins headers,
annotations, full-file hashes and separate segment digests. Only the acquisition
step accesses PhysioNet. Raw signals and cached features stay outside Git.

```sh
uv run --locked --group deep python -m scripts.cp_fetch
uv run --locked --group deep python -m scripts.cp_cache
uv run --locked --group deep python -m scripts.cp_study freeze
uv run --locked --group deep python -m scripts.cp_study leipzig mitdb svdb ltdb
uv run --locked python -m scripts.cp_report --write
```

For one offline patient recording provide synchronized leads in mV and the
original sampling rate. Use a fresh output path and no patient support labels.

```sh
uv run --locked --group deep python -m scripts.vft_review input.csv --column II --second-column V1 --fs 977 --conformal-review --output review.csv
```

The CSV appends `conformal_F_score`, `conformal_set`, `refer_F` and
`conformal_decision`. Filter on `refer_F=1` for newly deferred calls. Use
`--conformal-cap` only for the exploratory recording cap. The offline result
matched the study for all 38 F proposals across 4,261 rows of x104. On x0029
the decoder agreed with WFDB for both channels and the actual CSV replay
matched all nine referrals across 404 rows.
