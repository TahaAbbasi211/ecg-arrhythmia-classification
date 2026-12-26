# Bayesian review with a patient-specific label budget

## Design

Reuse the [previous active review](active_learning.md) patient splits,
rankers, four meta-encoders, initial five review requests, and consensus
decision. The first 20% of detector candidates and a gap of three candidates
remain excluded from scoring. The denominator for each external arm is fixed
across methods. Preserve all earlier parent predictions when seeking additional
reviews. An answer can only affect predictions after the end of its review
window and three more detections. In particular, reviewed events in the
original suffix keep the parent prediction even when the answer reveals an F.

A retrospective feasibility check on SVDB motivated the later windows.
Only two patients had a valid F example in the initial prefix, and neither
had a scored F. Of 21 scored F, the parent predicted two F, two V and 17 N.
No prefix-only sampler requiring verified patient F can recover any of those
17 N decisions. This finding informed design before the external replay.

Start with five reviews, stopping when both N and F are confirmed. If either
is missing, consider ten successive windows of 6% of the detection count
through 80% of the record. Request at most one label per window, at most
15 total. Count every answer, including Q and unmatched X. Stop immediately
after obtaining both anchors. All scores use offline feature normalization.
The scheduler reads candidate scores only in the current window.

For each candidate the prior is Beta with mass 1.5 and mean equal to the
clipped initial F score. Update the two parameters using F and non-F labels
weighted by exp(12 times the similarity minus 12). Similarity combines the
lower of the two lead waveform cosines with weight 0.6 and learned cosine
with weight 0.4. This is a local fractional likelihood approximation.
Use the mutual information between a Bernoulli answer and its Beta rate,
plus 0.18 times posterior mean, with a novelty multiplier between 0.65 and 1.
When N is missing, prioritize prior N calls using half the posterior non-F
mean. Skip windows below the acquisition threshold. Scores are uncalibrated.

## Development selection

A pilot using the previous shape contrast of 0.05 lost one N at every
acquisition threshold. Raise contrast to 0.10 for later support and retain
the prior decision for prefix-only support. Evaluate six thresholds on
patient-disjoint development predictions. Minimize lost N and false changes,
then maximize patients helped, recoveries outside the largest contributor
and total recoveries. Break ties by fewer labels then larger threshold.
Require zero incorrect development changes. Keep the three-change cap.

The primary policy is adaptive. Controls use the initial prefix only,
fixed 5, 10 and 15 reviews there, moving windows without the acquisition
threshold, without morphology weighting, or with a Gini score instead of
the Bayesian update. All share the original five requests. The two
component controls modify only subsequent acquisition. Compare separately
with the preceding study's fixed 15-request sequence.
