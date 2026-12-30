# Adaptive rhythm modeling and selective morphology checks

The offline rule withheld **9 of 64** remaining scored false S
in p02571. It retained all 91 correct S out of 117. Precision rose
from 58.71% to 62.33% and recall stayed at 77.78%. The nine changed
calls matched N. Another seven withdrawals were unscored. Every
withdrawal changes S to unresolved X and gets no credit for N.
The comparison starts from the [previous coupling study](adaptive_coupling.md).
The deployed classifier and mobile assets remain unchanged.

## Development and calibration

All 285 previously evaluated patients now count as development,
including p02571. The [frozen rule](../../src/arm.py) only inspects
remaining S on the previous complete rescue timeline. It cannot
move peaks, restore earlier abstentions or reclassify N, V or F.
Dense ventricular patterns are protected. All inference inputs are
unlabeled and come from one physical lead. Future context makes
this an offline method.

* Reuse the near-regular, broad-tail and irregular timing flags.
  Require at least three remaining flags per patient. Protect a
  changed pre-QRS window when both stable local templates disagree
  with it and the upstream S score exceeds 0.75.
* For weaker evidence require 12 measured S calls, frequent RR
  excursions, median incoming-to-outgoing ratio above 0.64 and
  median local scatter above 0.035. Require coupling above 0.63,
  incoming-to-outgoing ratio above 0.60 and bilateral RR context.
  Score the incoming interval relative to the preceding 40 seconds
  plus the greater of local 21-interval dispersion and its median
  across the patient's measured S calls.
* Require QRS correlation above 0.95, similarity above 0.75 to
  a regular pre-QRS template, cluster compactness above 0.80,
  at least 12 members, relative amplitude norm in [0.45, 2.25]
  and a nearby matching anchor. Pre-QRS windows approximate P-wave
  morphology and can include T-wave overlap.
* [Calibrate](../../scripts/arm_calibrate.py) the weaker branch
  using each patient's maximum score among candidate true S at
  either matching tolerance. Round the largest maximum up to a
  hundredth with a floor of 0.80 and only withhold above it. Abort
  calibration if the stronger branch would withdraw any true S.
  This is an empirical safeguard. It supplies no probability
  guarantee for a new patient.

Only three patients contributed true S to the weaker branch,
with 69, eight and three calls. The maximum of 0.87989955
in p02571 set the [threshold](results/arm-frozen.json) to 0.88.
Omitting that patient alone lowered it to 0.84 and cost seven
correct S on that record. The threshold is sensitive to p02571.
This omission analysis holds the exploratory feature choices fixed.

| Development comparison | False S | Correct S | Precision | False S on p02571 |
| --- | ---: | ---: | ---: | ---: |
| Previous | 1,200 | 6,697 | 84.80% | 64 |
| Previous timing flags alone | 975 | 6,697 | 87.29% | 60 |
| All timing flags and elevated scores without guards | 923 | 6,696 | 87.89% | 55 |
| Full rule with threshold 0.89 | 967 | 6,697 | 87.38% | 57 |
| Full rule with threshold 0.88 | 964 | 6,697 | 87.42% | 55 |

The full rule reduced false S in 15 patients. Of 301 withdrawals,
221 matched N, 15 matched V and 65 lacked a scorable reference.
The ungated comparison lost one true S in p01204. The full rule
kept the 1,450 correct V in p02833 and zero scored false S in p03956.
The [patient table](results/arm-patients.csv) and [withdrawal audit](results/arm-events.csv)
separate changes from unscored events.

## Independent mixed-rhythm validation

**Neither independent screen showed fewer scored errors.** All 21
eligible participants retained identical predictions under the full
rule. The pooled S precision of 83.03% accompanied low recall of
16.57%. Eight patients had no correctly detected S. Of 4,605 S
references, 2,132 had no matched peak and 1,699 were unresolved.
This limits how much a filter on existing S predictions can do.

Commit `ff1ea96` locked the threshold, implementation and primary
sample before scoring. We excluded 2,308 earlier participants and
duplicate signal digests. Each Icentia11k s00 segment needed at
least 100 N and one S annotation. Of 1,364 candidates, 364 were
previously screened for S by annotation only and 1,000 came from
p07000–p07999. The [first screen](../../configs/arm.json) took
100 patients ranked by early N count and 100 others by S count.
Early N used the [prior definition](adaptive_coupling.md).
Fourteen had fewer than ten original detections per minute and
qualified for this rescue policy, eight and six in the two arms.
[Results](results/arm-results.json) include all 14. Timing alone
withdrew two unscored calls, with no change in scored results.

Limited flagging during the first screen prompted an additional
[screen](../../configs/arm-repeat.json), recorded in `41651df`
before second-sample scoring. Among 600 new records in p08000–p08599,
select the 60 mixed records with the most N beats preceded by
55–80% of the rolling 25-interval median and followed by 100–140%
of that median. Ties in both screens use patient ID. Seven met
the same detector-failure criterion. The rule stayed frozen.
The [replication archive](results/arm-replication.json) includes
[patient counts](results/arm-replication.csv) and
[withdrawals](results/arm-replication-events.csv).
Reference labels inform cohort selection and outcome assessment
only on these patients.

| Outcome before and after | First screen | Replication | Descriptive total |
| --- | ---: | ---: | ---: |
| Eligible / screened | 14/200 | 7/60 | 21/260 |
| False S | 17 | 139 | 156 |
| Correct S / references | 513/2,810 | 250/1,795 | 763/4,605 |
| Patients with correct S | 9 | 4 | 13 |
| S precision | 96.79% | 64.27% | 83.03% |
| S recall | 18.26% | 13.93% | 16.57% |
| Unscored S | 75 | 28 | 103 |

These enriched samples describe detector failures. No general
population estimate or safety claim follows from the unchanged
outcomes. Patient-paired bootstrap comparisons (10,000 draws,
seed 42) give zero observed precision difference in each sample.
No independent participant triggered an intervention, so the risk
when the rule actually acts remains uncertain.

## What blocked the remaining changes

[Rematching](results/arm-audit.json) reproduced the previous and
final full confusion matrices for all 21 independent patients and
15 changed development patients at ±100 and ±150 ms. Matching
is one-to-one. Recall includes missed and unresolved beats. S
calls unmatched inside annotated regions count as false positives.

* Of 55 residual errors on p02571, 46 passed morphology but fell
  below the score cutoff, six lacked the required morphology
  support and three failed the rhythm checks. Lowering the threshold
  to 0.84 left 43 false S but reduced correct S from 91 to 84.
* In p08330, 120 N beats accounted for 120 of 156 pooled false S.
  The median incoming-to-outgoing interval ratio was 0.627, below
  the 0.64 patient gate. This blocked the weaker route before
  morphology or score could intervene. The record also had 82
  correct S. Future work should test local rhythm estimates in
  place of the single patient cutoff and reserve a fresh cohort.
  Both p08330 and p02571 should then be treated as development.
* No N, V or F output changed. There were no F references in the
  Icentia sample. The four [INCART impulse controls](results/arm-controls.json)
  retained 19 unresolved and 115 missed F, with zero correct F.
  These controls establish output stability only.

## Reproduction

Rebuild the [ACP caches](adaptive_coupling.md) first. The CSV
audit uses one physical lead and the existing repeated-channel
compatibility input. It reproduced each decision on 4,170 peaks
in p02571 and 4,634 in p07177. It refuses to overwrite its output.

```sh
uv run --locked python -m scripts.arm_calibrate
uv run --locked --group deep python -m scripts.arm_data
uv run --locked python -m scripts.arm_report --development
uv run --locked python -m scripts.arm_report
uv run --locked --group deep python -m scripts.arm_repeat
uv run --locked python -m scripts.arm_replication
uv run --locked python -m scripts.arm_audit
uv run --locked --group deep python -m scripts.arm_controls
uv run --locked python -m pytest -q tests/test_arm.py tests/test_arm_replication.py
uv run --locked --group deep python -m scripts.arm_review lead.csv --lead ECG --fs 250 --patient icentia-p02571 --output rhythm.csv
```

Credit to Tan et al. (2022), [Icentia11k v1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/),
[DOI 10.13026/kk0v-r952](https://doi.org/10.13026/kk0v-r952).
Icentia research derivatives use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Controls use the [St Petersburg INCART database](https://physionet.org/content/incartdb/1.0.0/).
