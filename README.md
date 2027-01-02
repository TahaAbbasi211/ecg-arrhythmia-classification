<p align="center"><strong>B I O V A N T A &nbsp; / &nbsp; E C G</strong></p>

# BioVanta ECG

**Lightweight ECG heartbeat classification for offline mobile inference and cross-database research**

[![CI](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/TahaAbbasi211/ecg-arrhythmia-classification)](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/releases/latest)
![Python](https://img.shields.io/badge/Python-3.12-32668c)
![Flutter](https://img.shields.io/badge/Flutter-3.47.9-12799c)
![Dart](https://img.shields.io/badge/Dart-3.13.7-165a82)
![PyTorch](https://img.shields.io/badge/PyTorch-research-b54220)
![Offline](https://img.shields.io/badge/offline-HGB%20163%2C323%20bytes-107266)
[![MIT](https://img.shields.io/badge/license-MIT-555)](LICENSE)

Taha Abbasi’s single-lead ECG research project pairs a NumPy inference engine with an independent Dart implementation. Inspect a beat, compare it with its recording template, and trace the model’s decision. **Experimental software for research and education only.** No diagnosis, treatment guidance or clinical decision support.

<p align="center">
<img src="docs/mobile_v4_monitor.jpg" width="260" alt="Released 4.0 Monitor showing a recorded waveform">
<img src="docs/mobile_v4_studio.jpg" width="260" alt="Released 4.0 Studio showing record 233">
</p>

Screenshots show [Android 4.0.0](https://github.com/TahaAbbasi211/ecg-arrhythmia-classification/releases/latest). This branch is **4.1.0-dev**. It adds quality flags, local reports, signed feature effects and reproducible evaluation. No new release has been published.

## Results worth inspecting

| Frozen HGB 3.1 with DSP 3.2 | Matched beats | Accuracy | S F1 | Matched macro F1 | Full macro F1 |
|---|---:|---:|---:|---:|---:|
| [Conventional DS2](docs/research/results/A.json) |49,570|94.75%|0.202|0.708|0.698|
| [Strict DS2](docs/research/results/B.json) |47,442|94.59%|0.188|0.704|0.693|
| [All 78 SVDB records](docs/research/results/D.json) |184,118|91.54%|0.411|0.720|0.679|

Strict DS2 removes record 202 because 201 appears in training. For the 21 unseen subjects, the patient bootstrap interval for matched macro F1 is 0.655–0.830. S recall is only 0.128. The [full score](docs/research/evaluation_protocol.md) includes missed references and extra classified detections. See [class S failures](docs/research/class_s_analysis.md), [patient-grouped S specialist experiments](docs/research/s_specialist.md), [pre-QRS CNN and RR study](docs/research/p_hybrid.md), [R-peak confirmation](docs/research/r_confirmation.md), [N/S rhythm study](docs/research/ns_rhythm.md), [multiclass screening](docs/research/vf_guard.md), [fusion review](docs/research/fusion.md), [V/F CNN and Transformer study](docs/research/vf_sequence.md), [contrastive V/F study](docs/research/vf_contrast.md), [V/F mixture of experts](docs/research/vf_moe.md), [multi-resolution V/F training](docs/research/vf_multirate.md), [test-time V/F adaptation](docs/research/vf_adapt.md), [masked pretraining and F review](docs/research/vf_ssl.md), [multi-task F recovery](docs/research/f_recall.md), [two-lead F recovery](docs/research/multilead.md), [Group DRO and morphology clustering](docs/research/group_dro.md), [few-shot patient prototypes](docs/research/few_shot.md), [active ECG review with 5 to 15 labels](docs/research/active_learning.md), [Bayesian review with adaptive budgets](docs/research/bayesian_review.md), [temporal review and confidence calibration](docs/research/temporal_review.md), [patient-level conformal review](docs/research/conformal_review.md), [domain-adaptive fusion review](docs/research/domain_review.md), [morphology metric learning and replay](docs/research/metric_replay.md), [multiscale temporal F review](docs/research/temporal_fusion.md), [adaptive N review and teacher–student learning](docs/research/residual_student.md), [change-point and disagreement review](docs/research/change_review.md), [patient-specific graph review](docs/research/graph_review.md), [diverse review with hierarchical priors](docs/research/diverse_review.md), [contextual bandits and shared review budgets](docs/research/bandit_review.md), [conservative review and reader-error simulations](docs/research/conservative_review.md), [reviewer reliability and Bayesian second opinions](docs/research/reviewer_consensus.md), [reviewer drift and class safeguards](docs/research/reviewer_drift.md), [adaptive reviewer weighting and V risk](docs/research/reviewer_weighting.md), [group and patient V safeguards](docs/research/group_safety.md), [paired V and F non-inferiority](docs/research/safe_improvement.md), [two-lead peak validation](docs/research/peak_validation.md), [adaptive QRS templates and lead timing](docs/research/qrs_validation.md), [patient-specific N/S reclassification](docs/research/beat_reclassification.md), [pre-QRS and rhythm evidence](docs/research/p_rhythm.md), [S/V morphology clusters](docs/research/sv_clusters.md), [P timing and altered QRS morphology](docs/research/pt_timing.md), [temporal QRS graph study](docs/research/beat_graph.md), [percentile gates and graph attention](docs/research/percentile_gat.md), [cross-dataset graphs and patient prototypes](docs/research/domain_graph.md), [self-supervised ECG encoding and LOPO review](docs/research/encoder_lopo.md), [multiscale contrastive ECG Transformer and patient calibration](docs/research/multiscale_transformer.md), [cross-patient ECG retrieval and class prototypes](docs/research/cross_patient_retrieval.md), [morphology retrieval and conformal risk control](docs/research/morphology_risk.md), [patient-invariant metric learning and temporal voting](docs/research/patient_metric_voting.md), [patient-balanced metrics and worst-group DRO](docs/research/patient_balanced_dro.md), [multi-view morphology and adaptive candidates](docs/research/multi_view_morphology.md), [temporal contrastive calibration and selective risk](docs/research/temporal_contrastive_risk.md), [hierarchical calibration and external abstention results](docs/research/hierarchical_abstention.md), [selective experts and review routing](docs/research/selective_experts.md), [class calibration, morphology memory and counterfactual costs](docs/research/class_conditional_memory.md), [label shift and Bayesian prototype verification](docs/research/label_shift_bayes.md), [reliability-weighted S/V fusion and prototype checks](docs/research/reliability_fusion.md), [cross-patient alignment and single-lead validation](docs/research/cross_patient_alignment.md), [single-lead peak recovery and S validation](docs/research/robust_single_lead.md), [RR reconstruction and recovered beat classification](docs/research/recovered_beat_classification.md), [ventricular recovery and patient balance](docs/research/ventricular_recovery.md), [patient alignment, Group DRO and adaptive prototypes](docs/research/patient_invariant_recovery.md), [multiscale ventricular detection and RR consensus](docs/research/multiscale_ventricular_recovery.md), [pre-QRS and rhythm screening for S](docs/research/pre_qrs_rhythm.md), [local rhythm and beat-level template validation](docs/research/local_rhythm.md), [coupling intervals and pre-QRS clusters](docs/research/adaptive_coupling.md), [adaptive rhythm and mixed N/S testing](docs/research/adaptive_rhythm.md), [local rhythm segments and temporal contrast](docs/research/local_rhythm_contrast.md), [adaptive S-to-N correction and patient safeguards](docs/research/adaptive_expansion.md), [high-variability rhythm correction](docs/research/high_variability_rhythm.md), [episode-level correction in mixed rhythms](docs/research/rhythm_regimes.md), [ventricular verification of S calls](docs/research/ventricular_verification.md), [low-amplitude verification and morphology retrieval](docs/research/low_amplitude_verification.md), [adaptive retrieval weighting and patient-level calibration](docs/research/adaptive_retrieval_fusion.md), [adaptive morphology consensus](docs/research/morphology_consensus.md), [isolated beat verification](docs/research/isolated_beat_verification.md), [patient-adaptive pauses](docs/research/patient_adaptive_pauses.md), [beat context and morphology](docs/research/beat_context_morphology.md), [cross-patient waveform transfer](docs/research/cross_patient_waveform_transfer.md), [rhythm-conditioned ventricular detection](docs/research/rhythm_conditioned_ventricular_detection.md), [adaptive ventricular candidates and uncertainty gating](docs/research/adaptive_ventricular_candidates.md), [continuous morphology and prototype retrieval](docs/research/continuous_morphology_retrieval.md), [polarity-invariant morphology and cross-patient prototypes](docs/research/polarity_invariant_prototypes.md), [hierarchical calibration and multiple patient prototypes](docs/research/hierarchical_morphology.md), [short-pause ventricular verification](docs/research/short_pause_ventricular.md), [non-compensatory ventricular timing and morphology tracking](docs/research/non_compensatory_ventricular.md), [cycle length and cross-patient morphology](docs/research/cycle_length_disentanglement.md), [artifact-aware ventricular detection](docs/research/artifact_ventricular_detection.md), [low-amplitude QRS recovery](docs/research/low_amplitude_qrs_recovery.md), [patient-adaptive normal morphology](docs/research/patient_normal_morphology.md), [cross-patient normal template retrieval](docs/research/normal_template_retrieval.md), [offline S review](docs/research/s_review.md) and [external validation](docs/research/external_validation.md).

## From signal to score

```mermaid
flowchart LR
  A[Single lead] --> B[Resample to 360 Hz]
  A --> Q[Quality checks]
  B --> C[0.5–40 Hz filter and R peaks]
  C --> D[200-sample beats and RR]
  D --> E[84 features and recording template]
  E --> F[Frozen HGB JSON]
  F --> G[Weighted N / S / V scores]
  G --> H[Dart and Streamlit explorers]
  Q --> H
```

N includes mapped non-ectopic beats. S and V denote supraventricular and ventricular ectopic beats. F cannot be predicted. Q is excluded from classification. The [model card](docs/model_card.md) explains offline context, data limitations and uncalibrated scores.

## Try it locally

Run from the repository root with Python 3.12.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Choose record 100 to inspect five predicted S beats. Hosted Streamlit processes uploads on its server. The [Android app](docs/mobile.md) analyzes recordings offline, with English, Persian, RTL layouts, waveform playback, Beat X-Ray, R-R and Poincaré plots.

## Reproduce the research

```sh
uv sync --locked
uv run python -m scripts.verify_assets
uv run pytest -q
uv run python -m scripts.download_data --dataset mitdb
uv run python -m scripts.download_data --dataset svdb
uv run python -m scripts.download_data --dataset nstdb
uv run python -m scripts.run_full_pipeline
```

The pipeline validates all three [PhysioNet datasets](docs/datasets.md), fits and exports an isolated candidate, then evaluates the **frozen** model. See [training](docs/training.md) for nested CV and PyTorch runs and [evaluation](docs/evaluation.md) for additional stress tests.

## Explore the repository

| Area | Guide |
|---|---|
| `src/`, `scripts/`, `configs/` | [Architecture](docs/architecture.md) · [Installation](docs/installation.md) · [Reproducibility](docs/reproducibility.md) |
| `export/`, `mobile/`, `app/` | [Model export](docs/model_export.md) · [Edge AI](docs/research/edge_ai.md) · [Troubleshooting](docs/troubleshooting.md) |
| `docs/research/` | [Deep learning](docs/research/classical_vs_deep_learning.md) · [Explanations](docs/research/explainability.md) · [Quality and noise](docs/research/noise_robustness.md) · [Streaming](docs/research/streaming_validation.md) |
| `tests/`, `mobile/test/` | [Contributing](CONTRIBUTING.md) · [Limitations](docs/limitations.md) · [Roadmap](docs/roadmap.md) · [Changes](CHANGELOG.md) |

Use [CITATION.cff](CITATION.cff) for software attribution and cite the [original research and datasets](docs/research/references.md) separately. Code is distributed under the [MIT license](LICENSE).
