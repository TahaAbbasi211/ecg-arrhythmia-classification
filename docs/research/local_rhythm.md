# Local rhythm and beat-level pre-QRS validation

The offline rescue policy withdrew 37 of the 118 scored false S calls
in development record p02571 while retaining all 91 correct S calls.
It also recovered three S across two of 18 participants in a separate
confirmation sample. One participant gained their first correct S.
Production inference and export files remain unchanged.

## Independent confirmation

Commit `e5b9180` fixed the isolated-beat extension and listed the
175 remaining S-positive s00 records in the two Icentia11k screening
pools spanning p05000–p05999. IDs and waveform digests are disjoint
from previous participants. The selection uses reference S counts,
with no selection by model outcome. Only 18 segments had fewer
than ten original detections per minute, the existing criterion for
this single-lead rescue study. All 18 have reference S. This sample
cannot establish performance on the full population or on S-negative
patients.

| S outcome | Previous policy | First local policy | Final local policy |
| --- | ---: | ---: | ---: |
| Correct calls | 26 | 27 | 29 |
| False positives | 11 | 11 | 11 |
| Unscored calls | 7 | 7 | 7 |
| Precision | 70.27% | 71.05% | 72.50% |
| Recall | 41.94% | 43.55% | 46.77% |
| Patients with a correct S | 15/18 | 15/18 | 16/18 |

Of 62 S references, p05182 supplied two recovered S and p05487
supplied one. Excluding p05182 leaves one extra true S and no
coverage gain. The paired 95% bootstrap intervals for improvement
were 0 to 6.32 percentage points for precision and 0 to 14.55
points for recall. Both include zero. No S was withdrawn here,
so the development result for suppression still needs replication.
One S in p05286 had no matching peak. The single S in p05350
remained unresolved.

## Development target and error accounting

The [earlier policy](pre_qrs_rhythm.md) assigned 255 S in p02571.
Of these, 46 lacked a usable class label. All 118 scored false
positives matched N. The new rule moved 37 of these and three
unscored calls to X (unresolved). No peak moved or disappeared.
No credit was given for classifying these beats as N. **81 false S
remain.** Precision rose from 91/209 (43.54%) to 91/172 (52.91%).
Recall stayed at 91/117. The two populations overlapped in both
RR timing and pre-QRS morphology, limiting further suppression
without risking true S.

Across 210 development patients, 84 scored errors became X, including
44 N called S in p04608. The final policy added 31 correct S, two
unscored S and no new scored S errors. Coverage rose from 112/141 to
115/141. p02464, p04426 and p04759 gained their first true S.
Precision rose from 87.50% to 88.77% and recall from 24.26% to 24.40%.
Excluding p02571 left 47 fewer errors. The earlier suppression of
all scored false S in p03956 and all 1,450 correct V in p02833 were
preserved.

## Why the policy changed

Commit `8fb2084` froze the first local policy. Of 460 new patient
IDs from p05540 through p05999, the first screen selected the top
68 and bottom 88 S-positive segments by S count plus 24 S-negative
segments with the most V. Nine, 13 and one passed the detector
criterion respectively. In these 23 segments the initial rule changed
nothing. Coverage remained 10/22 and precision 545/612. The comparison
without local template checks increased net correct S by 11 but cost
one patient correct S and reduced precision in two patients. In
development the same comparison reduced precision in 20 patients.
The stricter template variant removed 74 scored errors and gained
18 S in development. See the [initial results](results/lpr-results.json)
and [paired counts](results/lpr-patients.csv).

Three isolated S missed in the first screen had negative correlations
with both local templates. That finding informed the extension. On
replay it recovered one S each in p05581, p05711 and p05796, bringing
coverage to 13/22. This sample is marked **revision** in the
[final archive](results/lpr-followup.json) and excluded from independent
confirmation. The policy was held fixed for the second screen.

## Signal processing and safeguards

1. Reconstruct RR on the verified candidate grid after filtering weak
   deflections. Compare each preceding interval with the mean over
   the preceding and following 40 seconds, requiring 12 intervals on
   each side for bilateral evidence. Count similar short-long cycles
   among nearby beats. The recurring rhythm decision also checks the
   distribution of S coupling ratios within the recording.
2. For each candidate, extract a centered 2–18 Hz window about
   240–70 ms before the QRS. Use up to 16 regular, high-quality
   anchors per side within 90 seconds. Exclude the candidate itself.
   Require at least six anchors on each side. Measure template agreement,
   within-side stability, amplitude relative to neighboring windows
   and candidate similarity to both templates. This is a P-wave proxy.
   No reference P-wave timing is available and T-wave overlap can
   affect the score.
3. Withdraw S only when stable local morphology resembles the candidate
   and the reconstructed timing is regular or borderline in a recurring
   rhythm. Only a previously unresolved X can become S. Require a
   strong QRS, agreement of classifier scores, low ventricular evidence,
   a premature interval and a changed pre-QRS shape. The
   [isolated extension](../../src/lpr_isolated.py) permits inverted
   windows in records with up to eight prior S calls when both local
   rates agree, surrounding intervals are regular and no similar
   short-long cycle repeats. Dense ventricular patterns are excluded.
   Decisions use no patient ID or reference class.
4. In a [sensitivity check](results/lpr-stability.json), remove the
   closest anchor on each side of each changed beat and rebuild the
   templates. Seven of 120 development changes reverted, including
   two scored withdrawals in p02571. All three changes in the revision
   sample and all three in confirmation survived. This check considers
   only changed beats and holds the other signals fixed.

The [event audit](results/lpr-events.csv) distinguishes scored
classes, unscored Q and unmatched U. [Patient counts](results/lpr-followup.csv)
use complete timelines matched one-to-one at ±100 and ±150 ms.
The S results agreed at both tolerances. Unresolved and missed beats
remain in recall denominators. Intervals use 10,000 paired whole-patient
draws with seed 42. The verification checks N, V, F, missed and review
columns and total reference support per patient. N and V predictions
did not change. Confirmation V recall remained low at 44/644.
Icentia contains no F here. In four [INCART impulse controls](results/lpr-controls.json)
both policies left 19 F unresolved and missed 115. No correct F was
observed. These checks cannot establish clinical performance.

## Reproduction

Build the [previous caches](pre_qrs_rhythm.md) first. Use a fresh
output filename for CSV review. Add `--initial` to replay the first
policy. Review needs one physical lead, future context and the
previous repeated-channel compatibility input. The time grid is
360 Hz. The raw CSV audit reproduced 4,170 previous and initial calls
on p02571 and all previous and final decisions on p05711 (2,960)
and p05182 (3,208). Raw ECGs and temporary arrays stay local.

```sh
uv run --locked --group deep python -m scripts.lpr_data
uv run --locked python -m scripts.lpr_cache
uv run --locked python -m scripts.lpr_cache --held
uv run --locked python -m scripts.lpr_report
uv run --locked --group deep python -m scripts.lpr_repeat
uv run --locked python -m scripts.lpr_followup
uv run --locked python -m scripts.lpr_audit
uv run --locked python -m scripts.lpr_stability
uv run --locked --group deep python -m scripts.lpr_controls
uv run --locked python -m pytest -q tests/test_lpr.py
uv run --locked --group deep python -m scripts.lpr_review lead.csv --lead ECG --fs 250 --patient icentia-p05182 --output audit.csv
```

Data credit goes to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The separate controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
