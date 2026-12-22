# Sources and scope
* [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) and [directory introduction](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm) document record provenance and shared identity.
* [Supraventricular Arrhythmia Database](https://physionet.org/content/svdb/1.0.0/) supplies external recordings. [Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/) supplies controlled noise.
* [Pan and Tompkins, 1985](https://pubmed.ncbi.nlm.nih.gov/3997178/) motivated the detector. [de Chazal, O’Dwyer and Reilly, 2004](https://pubmed.ncbi.nlm.nih.gov/15248536/) motivated the morphology and interval benchmark.
* [WFDB bxb](https://physionet.org/physiotools/wag/bxb-1.htm) provides an evaluation comparator. This repository implements a separate greedy pairing rule.
* [Lundberg and Lee, 2017](https://arxiv.org/abs/1705.07874) describe SHAP. The local equal-branch attribution uses a different reference. [Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html) describe temperature scaling.
