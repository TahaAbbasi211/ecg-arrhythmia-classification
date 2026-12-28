# Self-supervised ECG encoding and patient-held-out S review

**The locked automatic rule left all 64 S-to-V errors in SVDB 852
unchanged.** It made no automatic changes in 1,144 historical windows.
Relaxing the rule to a score above 0.75 recovered 62 S but also changed
four N and four true V to S. We rejected that rule. The production
classifier and the default CSV remain unchanged.

A subsequent exploratory rule flagged **four** of the 64 errors in 852.
All four were S according to the reference. Applying those suggestions
in a retrospective replay would leave **60**. We designed this rule
after inspecting LOPO outcomes, including 852. We therefore show its
proposals separately from the locked predictions. On an additional 18
hours it flagged two more S, both in the same Long-Term AF record. The
results do not establish an automatic improvement on new patients.

## What was held out

We started from the [domain graph decisions](domain_graph.md) with the
same peaks and exclusions. Of the 64 remaining S errors in 852, 57 were
among 88 residual V candidates. The other candidates were 25 N and six V.
The preceding stages have already used some of these records, including
852 in rule design. Leave-one-patient-out (LOPO) validation here applies
to the new classifier, negative mining and threshold calibration.

We grouped 1,144 windows by 397 identifiers. Repeated intervals remain
together, using patient mappings for European ST-T, INCART and LTSTDB.
Elsewhere record IDs are proxies for patients. All three LTSTDB samples
share the same 80 groups. A total of 155 groups had candidates, producing
155 nonempty outer folds. The other 242 groups pass through unchanged
and count in the aggregate metrics. Each of the 28,033 candidates received
one out-of-fold score per variant. The [fold manifest](results/encoder-folds.json)
stores group membership, cutoffs, mining counts and the protocol.

For each outer patient we partitioned all other candidate groups into
three inner folds. Each inner classifier trained on two folds and used
the third to calibrate thresholds. We excluded all windows of the outer
patient from both steps. Score ranking averages the three classifiers.
Each classifier must exceed its own threshold to change a retained V
to S. The thresholds depend on early timing, width, reference distances
and recurrence. Each stratum needs at least five negative and three
positive calibration examples. The cutoff is the larger of 0.75 and
the highest negative score plus 0.025. Scores are ranking statistics
without a calibrated probability interpretation.

## Encoder and morphology-aware hard negatives

The [reusable encoder](results/encoder-ssl.json) is a compact masked
autoencoder trained locally from scratch. Its pretraining population
is limited to 22 MIT-BIH DS1 records, so large-scale foundation model
transfer remains untested. The pretraining script used detector peaks
without reading beat annotations. The sources were disjoint from the
evaluation IDs, including the 201 and 202 identity check.

For each of 51,339 detections we detrended and normalized two views
per lead. The wide view samples every second point from 104 samples
before the peak to 86 after it on the 360 Hz grid. The pre-QRS view
covers samples −104 through −9. A shared 96–96–32 network learned from
noisy inputs with 30% masking in eight-sample blocks. The objective
combines reconstruction of masked and clean inputs with embedding
consistency. Mean training loss in the first and last 100 of 1,600
steps was 0.342 and 0.114. This is a training diagnostic only.

Frozen embeddings describe each lead and view. We compare the query
against retained N, S and V predictions within 480 beats on either
side, excluding the query. These are offline features using future
context. Cosine distances for the wide and pre-QRS views combine with
preceding and following RR differences. The resulting 24 features
supplement 62 graph and prototype features.

Inside training only, negatives are ranked within each patient by
distance to local predicted S and similarity to annotated S in that
training patient when available. The closest quarter, at least one,
get fourfold sampling weight and 2.5-fold fitting weight. Sampling caps
each patient at 80 examples per stratum for S, V and other outcomes.
Each inner model uses 20 balanced extremely randomized trees. The base
control omits encoder features from tree fitting. The unmined control
includes the features with uniform within-stratum sampling. All three
automatic comparisons use the same eligibility logic.

## Locked outcomes and review workload

Commit `8327930` fixed the encoder, models, budgets and automatic
threshold method before outer scoring. Two later confidence comparisons
were added while scoring was underway. At both 100 and 150 ms matching
tolerances the locked policy preserved the preceding decisions, including
all 74,034 true V detections at 100 ms. Consequently N, S, V and F
metrics were unchanged. In 852 there are nine true V and no F references.

| Policy across 397 groups | S recovered | Incorrect changes | V lost |
| --- | ---: | ---: | ---: |
| Locked automatic gate | 0 | 0 | 0 |
| Full score above 0.75 | 62 | 8 | 4 |
| All three variant scores above 0.75 | 18 | 2 | 2 |

The next table counts true S found in review queues at 100 ms. Each
budget is shared across all windows of a patient. The queues are selected
before consulting reference labels. Counts measure retrieval. Any
simulated correction requires a reviewer who accepts exactly the true S
and rejects all other calls. No human review was performed.

| Maximum reviews per group | Total reviews | Base hits | Encoder hits without mining | Encoder hits with mining | Groups with a hit using mining |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 155 | 48 | 50 | 50 | 50 |
| 5 | 713 | 176 | 179 | 182 | 62 |
| 10 | 1,335 | 288 | 301 | 295 | 65 |
| 15 | 1,880 | 374 | 381 | 375 | 65 |

Mining helped at five reviews and trailed the unmined encoder at ten
and fifteen. With a ten-review limit the mined encoder found three S
in 852, 19 across five of 18 historical SVDB test groups and 27 across
six of 80 LTSTDB groups. These subsets describe earlier splits. In this
LOPO experiment each patient is excluded individually, so the other
historical test groups can enter the training set.

## Exploratory rule and separate replication

After inspecting errors, we tested a separate [proposal rule](../../src/encoder_exploratory.py).
It looks for a distinctive nearest S embedding separated from N and V
with a gap to the other S neighbors, or a high score with close S
timing and low V burden. It flagged four true S in 852, two in
Long-Term AF 120 and one in LTSTDB s30771. No other historical calls
were flagged at either tolerance. The four flags for 852 were outside
the first 15 score-ranked candidates. They should not be added to the
queue results as independent evidence.

Commit `efe5f8b` locked these flags before testing the additional
[signal manifest](../../configs/encoder-external.json). We sampled one
complete hour with the most S references per recording, favoring the
earliest tie. This is an enriched sample. Sixteen returning
[Long-Term AF](https://physionet.org/content/ltafdb/1.0.0/) records
used hours after the first hour. Their historical windows ended at
minute 30. Each patient's readout was refitted excluding all their
historical data. Two [NSRDB](https://physionet.org/content/nsrdb/1.0.0/)
recordings outside the 397 groups contributed no eligible candidates.
They have appeared in earlier project research.

Twelve of the 18 recording hours yielded 2,216 candidates, including
1,071 S called V. The locked rule changed none. The exploratory rule
flagged two correct S in record 22, with no incorrect proposals at
either tolerance. Accepting both would reduce S called V from 1,099
to 1,097 over all 18 hours and preserve all 1,575 true V at 100 ms.
The concentration in one returning patient limits interpretation.
See the [external and retrospective counts](results/encoder-check.json).

## Reproduction

Start from the [domain graph caches](domain_graph.md#reproduction).
Use a scratch checkout to regenerate artifacts. The external command
downloads the selected PhysioNet signal ranges and verifies the manifest.
Keep ECGs, scores and intermediate arrays local.

```sh
uv run --locked --group deep python -m scripts.encoder_pretrain
uv run --locked python -m scripts.encoder_cache fit calibrate target test long nsr ltstdb ltstdb_next ltstdb_third
uv run --locked python -m scripts.encoder_lopo
uv run --locked python -m scripts.encoder_report
uv run --locked python -m scripts.encoder_export
uv run --locked python -m scripts.encoder_external
uv run --locked --group deep python -m scripts.encoder_check
uv run --locked python -m pytest -q tests/test_encoder_lopo.py
uv run --locked --group deep python -m scripts.pv_review signal.csv --leads ECG1 ECG2 --fs 128 --encoder-audit --output review.csv
```

The [window archive](results/encoder-records.json) reproduces the
[grouped results](results/encoder-summary.json). The optional CSV uses
the [portable ensemble](results/encoder-review.json) fitted without 852.
It cannot provide independent scores for other training patients. Use
the LOPO script for those. For an input file the rank is local to that
file. The CSV separates score, minimum margin, rank, exploratory flag
and automatic decision. A flag of one recommends review of a V call
for possible S. It leaves the automatic decision intact. We verified
all 2,670 peak positions and the scores and margins of all 88 candidates
in 852 against the archived fold.
