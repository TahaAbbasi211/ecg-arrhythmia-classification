# Residual P timing and altered QRS morphology

The offline timing audit corrected **14 of 110** S beats called V in
SVDB 852. All nine correctly classified V beats were preserved. Record
852 was used for development. The corrections in SVDB were concentrated
in three recordings. The final rule made no changes in the additional
long-term recordings or on 16 newly evaluated NSRDB waveforms.

The comparator is the [single guarded S/V model](sv_clusters.md) with its
original weights. Its full SVDB baseline includes development records.
The previous four-fold result used different models for different folds.
The timing audit is optional and has no effect on production inference.

## Paired results

We held the detected peak grid and exclusions fixed, matched references
one-to-one within 100 ms and included missed beats and unmatched calls.
Only retained V predictions can change to S. Both the full audit and the
150 ms sensitivity analysis found 27 correct changes with no incorrect
changes or per-window regressions. All 71,936 previously correct V calls
were preserved at 100 ms. The pooled totals include development data,
repeated recordings and patients used to revise safeguards.

| Cohort | S called V before | After | Corrections | Correct V retained |
| --- | ---: | ---: | ---: | ---: |
| SVDB 852, development | 110 | 96 | 14 | 9 |
| SVDB replay subset, 18 IDs | 109 | 101 | 8 | 2,274 |
| All [SVDB](https://physionet.org/content/svdb/1.0.0/), 78 IDs | 1,077 | 1,053 | 24 | 8,124 |
| Historical archive, 756 windows including SVDB | 2,629 | 2,602 | 27 | 47,827 |
| [Long-Term ECG](https://physionet.org/content/ltdb/1.0.0/), 7 IDs | 2 | 2 | 0 | 20,795 |
| [Long-Term AF](https://physionet.org/content/ltafdb/1.0.0/), 12 additional IDs | 169 | 169 | 0 | 3,314 |
| [NSRDB](https://physionet.org/content/nsrdb/1.0.0/), 16 new waveforms | 1 | 1 | 0 | 0 |
| All 886 windows | 2,801 | 2,774 | 27 | 71,936 |

The first three rows overlap the archive. The SVDB gains came from 828
(two), 852 (14) and 892 (eight). The other three corrections came from
MIT-BIH 222 (two) and Long-Term AF 51 (one). No V-to-S errors were added.
SVDB still had 425 true V beats labeled S.

| Metric | 852 before | 852 after | SVDB before | SVDB after |
| --- | ---: | ---: | ---: | ---: |
| S precision | 77.387% | 78.873% | 74.503% | 74.583% |
| S recall | 47.975% | 52.336% | 46.352% | 46.549% |
| S F1 | 59.231% | 62.921% | 57.149% | 57.322% |
| V precision | 5.455% | 5.960% | 84.952% | 85.166% |
| V recall | 100% | 100% | 81.706% | 81.706% |
| N F1 | 96.622% | 96.622% | 97.325% | 97.325% |

There were no F references in 852. All 23 SVDB F beats remained missed
or misclassified. N and F predictions and their metrics were unchanged.
Low V precision in 852 remains a major limitation. Removing 852 leaves
only 10 SVDB corrections. The 2.23% reduction in S called V has a
descriptive 95% bootstrap interval of 0.00–5.59%. We resampled the 78
sorted recording IDs in pairs across methods with replacement 10,000
times using NumPy default_rng with seed 42. Each estimate divides total
corrections by original S-as-V errors. This interval conditions on the
chosen rule and omits the effect of tuning.

## What was held out

1. The original S/V fitting and calibration groups plus 852 supplied
   419 development windows. Commit `c41e530` fixed the first rule.
   In the other 337 historical windows it corrected 11 S and introduced
   four V errors and one N error. This replay includes later windows
   from previously seen patients. The 18 SVDB replay IDs exclude 852
   and the original S/V training and calibration IDs.
2. Commit `35e339c` restricted long pauses and ambiguous QRS changes
   after inspecting replay errors, including three V losses in SVDB 880.
   On the first six hours of seven LTDB and twelve LTAFDB recordings
   outside the 756-window archive it recovered one S in AF 101 but
   lost 13 true V calls in AF 01. These 19 recordings had been used in
   [prior research](vf_guard.md). Results after this point are retrospective
   for both the historical and long-term groups.
3. Commit `fb0baad` limited the normal-like QRS route to a preceding
   interval of at most 450 ms. This preserved the 13 V calls at the cost
   of the AF 101 correction and four other corrections in the archive,
   including one in 852. We evaluated that fixed rule on 16 NSRDB
   waveform IDs excluded from previous signal processing studies. The
   project had previously inventoried annotation counts for F. We excluded
   the two NSRDB signals used in the earlier F experiments. For each new
   ID we selected the complete hour with most reference S symbols, then
   most V symbols, breaking ties by earliest hour. This enriches the sample
   and precludes estimating population prevalence. Reference labels
   were unavailable to feature extraction and decision logic.

The NSRDB hours contained 28 S references, one S called V, and only one
V reference, already misclassified at baseline. No candidate met the
initial eligibility criteria. This checks abstention on new recordings.
It cannot establish improved S recovery or protection of correct V calls
in new patients. Recording IDs serve as patient proxies where no explicit
mapping is available. Additional two-lead patients with frequent confirmed
S and V and enough eligible S anchors are needed for a prospective test.

## Signal processing and decisions

- Start from the original predicted N and S calls. Require at least 32
  suitable N anchors and 12 early S anchors bracketed by N. Do not feed
  corrections back into either bank. Use both past and future context.
- Align 24 similar normal beats to the preceding R using QRS slope
  similarity, RR and proximity. Estimate their median T-region signal
  at the candidate's actual elapsed time after that R. Fade this estimate
  near the following atrial region. Subtract it in both leads, detrend
  and smooth the residual in samples −76 to −24 on the 360 Hz grid.
- Measure the interval from the maximum two-lead residual magnitude to
  the detected R as a P-to-QRS timing proxy. Compare shape and timing
  with the closest predicted S beats by paired RR intervals. P and T
  landmarks have no independent reference here. The interval is an
  estimate and cannot establish a clinical PR interval.
- Compare normalized QRS slopes to the normal template and estimate
  width from the central 80% of derivative energy. A morphology departure
  flags a possible aberrant beat. Markedly widened complexes are excluded.
  The altered route requires closer timing agreement and stronger residual
  evidence. The flag is a research heuristic with no aberrancy labels.
  The [implementation](../../src/pt_timing.py) contains all thresholds.

| Diagnostic variant | 852 correct / wrong | SVDB correct / wrong | All windows correct / wrong |
| --- | ---: | ---: | ---: |
| Final | 14 / 0 | 24 / 0 | 27 / 0 |
| Normal-like QRS route alone | 5 / 0 | 13 / 0 | 15 / 0 |
| Omit T subtraction | 10 / 0 | 16 / 0 | 19 / 4 |
| Remove P checks | 44 / 5 | 57 / 7 | 66 / 24 |

These variants use the same timeline and fixed thresholds. Their results
are sensitive to the development choices. The [summary](results/pt-summary.json)
and [record counts](results/pt-records.json) include both tolerances,
all earlier decisions, controls and source digests.

## Reproduction

Start with the [S/V caches](sv_clusters.md#reproduction), verified local
LTDB files and [six-hour LTAFDB prefixes](../../configs/ltafdb-6h.json).
The NSRDB command retrieves the selected PhysioNet signal ranges and
checks the [recorded hashes](../../configs/pt-nsr.json). Keep waveforms
and caches local.

```sh
uv run --locked python -m scripts.pt_cache develop
uv run --locked python -m scripts.pt_cache replay
uv run --locked --group deep python -m scripts.pt_external
uv run --locked --group deep python -m scripts.pt_nsr
uv run --locked python -m scripts.pt_report
uv run --locked python -m pytest -q tests/test_pt_timing.py
uv run --locked --group deep python -m scripts.pv_review signal.csv --leads ECG1 ECG2 --fs 128 --pt-audit --output audit.csv
```

The example expects two synchronized leads in mV and a new output file.
The extra columns report estimated timing in samples, similarity, support,
residual magnitude relative to QRS, width ratio, altered morphology and
the final decision. Unsupported features stay blank. All 2,670 peaks and
decisions in the 852 CSV matched the final cache replay.
