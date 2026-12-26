# Few-shot F recovery for an incoming patient

## Prespecified evaluation

This is offline research. Compare against the previous [confirmed Group DRO rule](group_dro.md)
on the same evaluation suffix. On 128 Hz sources the comparator retains the established low-rate
labels. Evaluate the new two-lead rule at 128 Hz separately as an extension of the earlier protocol.
The source cohorts have been inspected before. All test patients are held out of encoder training
by the project identifiers. There is no universal identity key across databases.

Order recordings within each patient by record identifier and then by block start. This is a
deterministic order, without a guarantee of chronology across separate recordings. Reserve the
first floor(n/5) detections for calibration and skip three more before scoring. The inputs include
offline block templates computed without labels, including later beats. For LTSTDB, construct each
sampling arm separately, with separate calibration and no transfer between arms. The enriched
and remaining windows were selected using reference F counts. Never pool them with the first
ten minutes or count the same person in separate arms as independent evidence.

Use the first available valid examples of N, V and F up to the shot limit for each class. Calibration
simulates a reviewed prefix. Finding those examples can require examining far more than 15 beats.
No query labels enter feature extraction, support selection, or adaptation. Patients without
a usable N and F example retain the comparator on every query. Never use an F support beat as a
true positive. All scored beats, missed references, extras and referrals retain their original
accounting. Assign unmatched references at the split by the midpoint between the surrounding
detection times. Reconcile prefix, gap and query against the complete previous matrix per patient.

The primary rule uses at most five shots per class, with one and three as controls. Only previous
N predictions can become F. Protect S and V exactly. Require no lost correct N and no drop in
precision, recall or F1 for protected classes. Evaluate one, three and five shots at the same
cutoffs. Report the supervised control, two seeds with and without 208, removal of waveform
confirmation, waveform-only matching and removal of the three-intervention patient cap.

Choose the thresholds on development folds only. Reject any false change. Maximize the number
of beneficiaries, then gains outside the largest contributor, then total gains, then the
lexicographically greatest threshold tuple. Use paired patient bootstrap intervals. Check how
many gains remain after excluding the largest contributor. Retain the previous classifier if
the gains depend on isolated patients or any protected metric falls.
