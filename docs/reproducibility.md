# Reproduction checklist
1. Record git rev-parse HEAD and git status --short. Start from a clean checkout and use uv sync --locked.
2. Run the tests and asset verifier before downloading anything. The full databases are optional for ordinary CI.
3. Follow [acquisition](datasets.md), [training](training.md) and [evaluation](evaluation.md). Keep local runs and data out of Git. The one-command core workflow is `uv run python -m scripts.run_full_pipeline` after download.
4. Save the generated experiment.json alongside the model. Compare checksum, dataset version, configuration, seed and dependency versions. Compare metrics using identical populations. A rebuilt candidate may differ due to early stopping, library versions and floating-point reductions.
5. For this study use the [baseline environment](upgrade/BASELINE_AUDIT.md) and [experiment index](upgrade/EXPERIMENT_LOG.md). Locked CI runs newer scikit-learn. The shipped artifact and fixed input manifests are the primary references.
