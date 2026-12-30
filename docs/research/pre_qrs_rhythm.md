# Pre-QRS and rhythm screening for S

In p03956, the new rule withdrew all 162 scored false S calls by
assigning X (unresolved). The original beat times remained in the
timeline. The segment had no S references. Of the 162 calls, 158
matched N, two matched V and two were unmatched inside annotated
regions. Another 20 unscored S calls also became X. None of these
withdrawals counts as a correct N or V. Precision on this record
alone is undefined after abstention.

This is an offline research experiment on the single-lead rescue
path. The deployed model and exported assets are unchanged.

## Independent screen

Commit `5103ff0` fixed both the policy and the first selection before
scoring new participants. Of 540 Icentia11k s00 segments from p05000
through p05539, we took the 90 with the most S annotations and the
54 with the most N among S-negative segments. Patient IDs break ties.
As in the [previous study](multiscale_ventricular_recovery.md), only
segments with fewer than ten original detections per minute entered
the rescue evaluation. This left 12 and 10 participants respectively.
The denominator is 22 detector failures. No performance estimate here
applies to the entire screening population.

| Outcome | Multiscale consensus | With screening |
| --- | ---: | ---: |
| S precision | 683/721 (94.73%) | 688/722 (95.29%) |
| S recall | 683/3,849 (17.74%) | 688/3,849 (17.87%) |
| Scored false S | 38 | 34 |
| Unscored S predictions | 58 | 60 |
| Patients with any correct S among those with S | 12/12 | 12/12 |
| V precision | 67/70 (95.71%) | 67/70 (95.71%) |
| V recall | 67/439 (15.26%) | 67/439 (15.26%) |
| N precision / recall | 99.98% / 25.47% | unchanged |

p05209, p05456 and p05218 gained one correct S each. p05387
gained two. The other two additions in p05218 lacked scorable
labels. All four withdrawn false calls were N in p05267.
The paired patient bootstrap 95% intervals for the gains were
0.008 to 4.469 percentage points in precision and 0.029 to 1.191
points in recall. The number of patients benefiting was small.
Patient coverage was already at its maximum in this sample.

## Separate stress screen

After seeing that all 12 S-positive participants in the first
screen had at least one correct S at baseline, we added a separate
[challenge](results/psr-challenge.json) without changing the policy.
Commit `8a3a298` records this selection. Among 396 remaining segments,
we ranked the 40 most irregular by median local RR scatter on N,
S and V annotations, assigning a score of zero below 1,000 beats.
We then took 60 of the remaining S-positive segments with the most
S annotations (3–13 each). The same detector gate retained 15 and
eight patients respectively. The two screens use disjoint IDs and
waveform hashes.

The full policy made no changes in these 23 patients. S precision
remained 21/47 (44.68%), recall 21/55 (38.18%) and coverage 6/8.
All 15 irregular segments lacked reference S but contributed 24
of the 26 false calls. The rhythm-only variant removed 18 errors
in p05459, where template coherence of 0.762 blocked abstention in
the full policy. The two uncovered patients differed. In p05531
four S were unresolved and one was missed. In p05461 all four S
were missed, beyond the reach of a fixed-peak classifier. See the
[individual counts](results/psr-challenge.csv). Neither independent
screen demonstrated increased patient coverage.

## What the two checks contribute

The 165 previously seen patients were used for development, including
p03956. All thresholds reflect that exploration. The main S results
at ±100 ms also held at ±150 ms.

| Development policy | Correct S | False S | Precision | Recall | Patients covered |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior consensus | 4,622 | 900 | 83.70% | 25.29% | 92/121 |
| Rhythm and QRS gates without pre-QRS validation | 3,120 | 550 | 85.01% | 17.07% | 92/121 |
| Suppression with pre-QRS validation, no additions | 4,622 | 709 | 86.70% | 25.29% | 92/121 |
| Full policy | 4,673 | 709 | 86.83% | 25.57% | 94/121 |

The rhythm-only comparison lost 1,502 net correct S and hurt six
participants in development. It did better than the full policy on
the first independent sample (691 correct, 28 false). We retained
the prespecified full policy. The development result illustrates
the cost of clearing S across a whole irregular recording when
its pre-QRS morphology is repeatable.

With both checks, 217 S became X in development, including 26
unscored calls. All 51 X-to-S changes matched S in 12 patients.
p01995 and p02456 each gained their first true S. p00770 supplied
19 of the 51 gains. Removing p03956 left 29 fewer false S and raised
precision from 86.23% to 86.83%. The V result on p02833 stayed at
1,450/1,450 correct with one scored false positive. This target
remains a development observation.

## Inference and sensitivity

1. Keep the 360 Hz peak timeline from multiscale consensus. Normalize
   RR intervals by a running median of 25 intervals. Also reconstruct
   a second series after removing weak interval boundaries, using the
   earlier 21-interval window. Local scatter is the rolling median
   absolute deviation of the interval ratios from one.
2. Use strong QRS complexes similar to the patient's dominant
   morphology, with regular intervals on both sides, excluding S and V.
   Filter the robustly normalized lead at 2–16 Hz. Center and normalize
   windows from about 250 to 65 ms before each peak. Reject edges,
   impulses and flat windows. A median template requires at least
   30 usable anchors. Coherence is the median correlation of anchors
   with the template. This is a P-wave proxy. There are no P-wave
   fiducials here, and overlapping T waves may affect the measurement.
3. Outside the dense ventricular pattern, require at least three S
   calls with measured repaired timing. Both record-wide scatter and
   median repaired scatter near S must exceed 0.10. If at least 60
   usable anchors also give coherence below 0.60, abstain on every
   S in the segment. This can suppress true S in a mixed rhythm.
4. Only an existing X can become S. Require strong multiband QRS
   evidence, correlation above 0.98, near-normal amplitude and slope,
   classifier agreement, low V scores and a premature interval with
   a return toward baseline in either series. The pre-QRS template
   must be coherent and the candidate must differ from it within
   bounded amplitude and correlation ranges. Dense ventricular
   patterns are excluded. [Exact gates](../../src/psr_policy.py)
   use no patient identifier, annotation or target count.

In p03956, 638 anchors gave coherence 0.489. The two scatter measures
were 0.219 and 0.210. Rebuilding the template separately from even
and odd anchors gave 0.448 and 0.517. Both remain below the cutoff.
For p05267 the full value was 0.5987. Both halves exceeded 0.60
(0.619 and 0.610). Therefore the only observed false-positive
reduction on the first independent screen depends on template
sampling. The [anchor audit](results/psr-stability.json) uses the
same recording for both halves and is a sensitivity check only.

## Accounting and limitations

Every timeline was matched one-to-one at both tolerances. Missed
references and unresolved beats stay in recall denominators. Unmatched
class predictions inside annotated regions count as errors. Q and
out-of-coverage predictions are tracked separately. The bootstrap
resamples whole patients 10,000 times with seed 42. A draw needs
both precision denominators to be positive. See the [precision
intervals](results/psr-intervals.json), [patient changes](results/psr-patients.csv)
and [complete matrices](results/psr-results.json).

The verifier checks N, V and F prediction columns and class support
for each patient, including unclassified and missed references.
Icentia supplies no F here. The four historical [INCART impulse
controls](results/psr-controls.json) had unchanged matrices, with
19 unresolved and 115 missed of 134 F. Zero correct F leaves no
evidence for a claim of useful F recovery or broader non-inferiority.

The largest remaining development errors illustrate why a segment-wide
veto needs limits. p02571 retained 118 N-to-S errors alongside 91
correct S. p04608 retained 101 false S, including 40 V, alongside 20
correct S. In the first independent screen p05428 had nine V called S.
The next experiment should estimate template stability over local
windows and evaluate beat-level decisions on mixed rhythms. A fresh
screen needs participants with reference S and zero correct baseline S
to measure whether patient coverage improves.

## Reproduction

Build the earlier multiscale caches first. The manifests contain
annotation counts and source digests. Selection uses annotations
only for study sampling. Signal processing and decisions use the
ECG alone. The raw files and intermediate arrays remain local.

```sh
uv run --locked --group deep python -m scripts.psr_data
uv run --locked python -m scripts.psr_cache
uv run --locked python -m scripts.psr_cache --held
uv run --locked python -m scripts.psr_report
uv run --locked --group deep python -m scripts.psr_challenge
uv run --locked --group deep python -m scripts.psr_controls
uv run --locked python -m scripts.psr_intervals
uv run --locked python -m scripts.psr_stability
uv run --locked python -m pytest -q tests/test_psr.py
uv run --locked --group deep python -m scripts.psr_review lead.csv --lead ECG --fs 250 --patient icentia-p03956 --output audit.csv
```

The CSV audit requires a single physical lead and a new output file.
It uses future context and the earlier repeated-channel compatibility
input. The raw CSV replay reproduced all 6,344 previous and final
labels on p03956 and all 2,805 on p05267.

Data credit goes to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
The Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The separate controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
