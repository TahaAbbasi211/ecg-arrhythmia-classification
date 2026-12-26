# Masked ECG pretraining and patient-invariant representation learning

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
