# Dataset card
| Input | Records | Sampling and use |
|---|---:|---|
| [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/1.0.0/) |48|360 Hz. Select MLII by name after excluding paced records 102, 104, 107 and 217. DS1 training and DS2 evaluation.|
| [SVDB](https://physionet.org/content/svdb/1.0.0/) |78|128 Hz. First channel, frozen transfer only.|
| [NSTDB](https://physionet.org/content/nstdb/1.0.0/) |15|360 Hz. Twelve electrode-motion stress records derived from 118/119 plus bw, em and ma noise sources.|

The [directory](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm) identifies 201 and 202 as the same subject. configs/patients.json uses representative record numbers as pseudonymous group IDs. No cross-database identity assumption. Historical ambulatory recordings and selected arrhythmia populations can differ from other leads and devices. Annotation quality, class imbalance and uneven S prevalence constrain interpretation. Follow the attribution and redistribution terms on each source page. Do not commit the downloaded databases.
