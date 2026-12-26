# Masked ECG pretraining and patient-invariant representation learning

**Research only.** The frozen rule sent 94 false F alerts to review across strict DS2 and European ST-T. It retained every correct F call and left all N, S and V predictions unchanged. It did not increase sensitivity or the number of correctly classified beats. Both DS2 referrals came from a single patient. There is no evidence here of a reliable gain for a new patient.

![Initial F alerts, referrals, true F losses and F1 changes](results/vfs-comparison.png)

## Independent-patient replay

Commit `f1dc0bf` fixed the models and thresholds before replay. The [audited results](results/vfs-summary.json) compare full events on identical detector outputs using the [event matching protocol](evaluation_protocol.md). Precision uses automatic F predictions after referral. All unresolved reference beats remain in the recall denominator. Each arrow starts from the previous rate-routed classifier. N, S and V precision, recall and F1 matched for every patient or record, both on matched events and with misses and extras.

| Cohort | Referrals / previous F calls | F precision (%) | F recall (%) | F F1 (%) |
|---|---:|---:|---:|---:|
| [Strict DS2](results/vfs-mitdb.json) | 2 / 226 | 62.39 → 62.95 | 36.43 | 46.00 → 46.15 |
| [European ST-T](results/vfs-edb.json) | 92 / 767 | 8.74 → 9.93 | 18.93 | 11.95 → 13.02 |
| [SVDB](results/vfs-svdb.json) | 0 / 81 | 2.47 | 8.70 | 3.85 |
| [Long-term ECG](results/vfs-ltdb.json) | 0 / 2,993 | 38.62 | 39.75 | 39.18 |
| [Long Term AF](results/vfs-ltafdb.json) | 0 / 416 | 0.00 | No F references | — |

The 95% paired bootstrap intervals use 2,000 draws over patients on strict DS2 and European ST-T, over records elsewhere. Patient linkage across databases is unverified. These intervals condition on fixed decisions and omit model selection variability.

* On strict DS2, the two alerts were reference N beats on patient 105. The change in F F1 was +0.15 percentage points [0.00, +0.51] with 1,998 valid draws. All 141 correct F calls among 387 F references were retained. Removing 105 leaves zero gain. The 66 V/F confusions were unchanged.
* On European ST-T, 23 of 79 patients had referrals. They comprised 85 N, two S, three V and two unmatched events. Patient e1301 contributed 39 referrals. Excluding that patient leaves 53. F F1 rose by 1.07 points [+0.04, +2.44]. All 67 correct F calls among 354 F references were retained. Only 9.93% of remaining automatic F alerts were correct.
* The 128 Hz cohorts retained their previous labels by design. Lifting the rate restriction sent ten false F alerts to review on SVDB and 38 on the AF control. On long-term ECG, unrestricted review referred 115 false alerts and 31 correct F calls. Recall fell from 39.75% to 38.69% and F F1 fell from 39.18% to 39.10%.

## Attribution and limitations

The following controls share the development thresholds. Each cell gives total referrals / true F calls lost. Single-seed controls use the binary and three-way encoders at that seed without cosine alignment. The frozen primary requires agreement across seeds and uses aligned three-way encoders.

| Configuration | Strict DS2 | European ST-T |
|---|---:|---:|
| Primary | 2 / 0 | 92 / 0 |
| No cosine alignment | 2 / 0 | 99 / 0 |
| Binary evidence only | 11 / 1 | 157 / 0 |
| Background evidence only | 41 / 5 | 328 / 7 |
| Scratch, seed 42 | 10 / 2 | 86 / 0 |
| Pretraining alone, seed 42 | 9 / 1 | 173 / 4 |
| Adversarial training alone, seed 42 | 7 / 1 | 111 / 1 |
| Both, seed 42 | 10 / 0 | 161 / 0 |
| Both, seed 73 | 5 / 1 | 134 / 1 |

The model with both losses at seed 42 reached F F1 of 46.77% and 13.96%. Its replicate lost one true F on each cohort. We kept the original primary rule. The alignment control matched its DS2 result and referred seven more false alerts on European ST-T. Lower patient identification accuracy alone does not establish a detection benefit.

For the three-way models, cosine alignment lowered mean V patient identification accuracy from 48.35% to 35.74% at seed 42 and from 41.30% to 37.43% at seed 73. Random chance ranged from 9.09% to 16.67% by fold. Across four folds, binary F average precision was 0.369 from scratch, 0.449 with pretraining, 0.389 with adversarial training, and 0.340 or 0.456 with both. Training on INCART and scoring MIT-BIH DS1 gave 0.639 or 0.496 for the combined binary models. In the opposite direction AP was 0.215 or 0.267. Both seed variation and distribution shift remain substantial.

## Protocol fixed before replay

Compare with [rate routing](vf_adapt.md) from the last experiment. This uses the Transformer at 180 Hz and above and the multi-resolution verifier below that rate. Strict MIT-BIH DS2 excludes 202. The five replay cohorts have already informed earlier work. The development folds exclude held-out patients from both pretraining and supervised fitting. No fresh cohort is claimed.

The primary target is improved full-event F F1 with unchanged N, S and V decisions. The new stage can refer a prior F call for review. It cannot recover an F already called N, S or V. A referral is a seventh output column after N, S, V, F, X and missed. It never counts as a correct diagnosis. Reference F referrals lower recall and all references stay in the denominator. Previous X calls retain their artifact-proxy meaning. Separate the number of referrals from the change in false F alerts. No clinical deployment.

### Training

Use four development folds over 54 MIT-BIH DS1 and INCART patients, two source-transfer fits and one development refit per configuration. Each fold builds an unlabeled template per recording. Draw 400 batches of 192 windows with equal patient mass from the training records. The two channels contain the normalized waveform and its template residual at 96 time points. Mask four of twelve time patches across both channels and reconstruct their clean values from a 48-dimensional encoding. Discard the decoder. No target or prior classifier score enters reconstruction. The refit pool has 237,235 detected windows.

Fine-tune with 22 timing and morphology features. Fit scaling on the supervised training rows. Use ten epochs of 4,096 draws, harder V examples after epochs three and six and a 24-dimensional latent vector. For binary V/F sampling use class masses 0.72 and 0.28 with inverse square-root patient frequency within class. The three-way variants reserve 30% for N, S and unmatched events together and scale the pair masses by 0.70. Exclude Q from supervision. The auxiliary identity classifier has separate heads by target and a reversed gradient rising to 0.12. The aligned models also minimize the mean cosine distance between equal-class beats from different patients with weight 0.5. Remove identity heads at inference.

[Development results](results/vfs-development.json) include average precision on matched V/F centers and a diagnostic on held-out V embeddings. For each patient with 40 or more V examples, use the first 20 to build a centroid and the last 20 for nearest-centroid identification within that fold. Identity labels for this probe never enter ECG prediction. Lower identification accuracy can reflect information loss as well as invariance. Compare seed 42 controls trained from scratch, with only reconstruction, with only gradient reversal, and with both. Repeat the combined and aligned configurations with seed 73.

### Selection

Of 329 routed F calls on development, 80 were correct, 110 were N and 139 were V. Search 63 combinations of two cutoffs on development only. Disallow losing any correct F, then maximize the number of patients with fewer false alerts, reductions excluding the largest contributor, and total reductions. Break ties with stricter thresholds. This includes model and threshold selection bias.

The [frozen rule](results/vfs-frozen.json) requires both binary models to give F scores at most 0.25 and both aligned three-way models to give background scores at least 0.10. These are uncalibrated scores. Keep lower-rate calls fixed and run unrestricted review separately. The primary rule referred 11 N and three V errors without losing a correct F in development. Full F precision rose from 24.32% to 25.40%. All 14 changes remained after excluding patient 208 from scoring. No replay cohort entered this search.

## Reproduction

Use Python 3.12 and the [previous study's local data and checkpoints](vf_adapt.md#reproduction). Regenerate the prior cache with `scripts.vfa_cache` if needed. Run each command from the repository root in a separate checkout when preserving archived results. The [report](../../scripts/vfs_report.py) alone uses committed results without ECG data or PyTorch.

```sh
uv run --locked --group deep python -m scripts.vfs_train full replicate scratch ssl_only adversary_only
uv run --locked --group deep python -m scripts.vfs_train tri_full tri_replicate tri_scratch tri_ssl_only tri_adversary_only tri_align tri_align73
uv run --locked python -m scripts.vfs_freeze
uv run --locked --group deep python -m scripts.vfs_evaluate mitdb edb svdb ltdb ltafdb
uv run --locked python -m scripts.vfs_report
uv run --locked --group deep python -m pytest -q tests/test_vfs.py
uv run --locked --group deep python -m scripts.vft_review app/samples/record_100.csv --column MLII_mV --fs 360 --output runs/vfs-review.csv --ssl
```

[Training](../../scripts/vfs_train.py) used CPU PyTorch 2.15.0. All 12 configurations include four held-out folds, two source-transfer fits and a full refit for 84 fits in total. Checkpoint loading uses local files in `runs`. The [evaluator](../../scripts/vfs_evaluate.py) verifies their hashes, input blocks and baseline matrices by unit. Each decision precedes reading reference labels. Local recording templates include future beats, so this offline workflow is unsuitable for streaming.

The [CSV comparison](../../scripts/vft_review.py) appends `ssl_decision` and the four primary scores to the earlier 21 columns. Scores are blank outside routed F calls. A decision of `REVIEW` leaves the beat unclassified. Use a new output path. The sample preserved all prior columns on 73 events. Portable and cached paths gave identical decisions on 7,544 detections across MIT-BIH 105 and 213 and SVDB 873. Scores matched within 0.000001 on all 179 routed F calls.

A follow-up should test a locked model on patients outside these repeatedly studied cohorts. To improve recall, measure recovery of F beats initially called N alongside the cost in N precision and recall. The current review stage cannot change those calls.
