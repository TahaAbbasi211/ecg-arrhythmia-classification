# Two-lead fusion for F recovery

Offline research only. Keep the previous combined F recovery as comparator, including referrals.
Only previously normal calls may become F. Protect every S and V prediction and require zero
new errors on correct N calls. Success requires additional true F on new patients, no decline
in N, S or V precision, recall or F1, and gains beyond a single patient. Assess each database separately.

## Protocol before external replay

Use the out-of-fold MIT-BIH DS1 and INCART predictions to choose the rule. Maximize the number
of beneficiaries among operating points with only correct changes. Break ties by gains outside the
largest contributor, total gains, lower required V density, then lexicographic threshold order.
Limit automatic interventions to the three highest qualifying scores per recording or block.
Report uncapped, individual seed, no-density, no-attention, mono and loose controls.
The separate top-three ranking is a hypothetical review workload and never changes labels.

Use the first ten minutes of all LTSTDB and audited SDDB records. Group LTST records by
patient prefix and use SDDB records as units. Exclude windows with no mapped beat annotations.
A rejected primary signal counts all annotated beats as missed for both models. A rejected
second lead preserves the previous decisions. Also report a separate challenge set selected by
the greatest F count among later complete aligned ten-minute blocks with F per record (earliest tie).
The inventories and signal quality were inspected before scoring. The two arms share patients.
Do not pool them or use challenge precision as a population estimate.
Replay MIT-BIH strict DS2 separately as a previously examined benchmark. No test threshold search.
Use the paired patient bootstrap with the existing seed and report valid replicates.
